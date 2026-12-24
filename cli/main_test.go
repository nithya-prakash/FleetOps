package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

const testKey = "secret-api-key-for-tests"

var t0 = time.Date(2026, 3, 2, 8, 0, 0, 0, time.UTC)

// fakeClock replaces time.Now and the sleep between --wait polls.
type fakeClock struct{ now time.Time }

func (c *fakeClock) Now() time.Time { return c.now }
func (c *fakeClock) Sleep(_ context.Context, d time.Duration) error {
	c.now = c.now.Add(d)
	return nil
}

type result struct {
	code           int
	stdout, stderr string
}

func runWith(t *testing.T, url string, clock *fakeClock, args ...string) result {
	t.Helper()
	env := map[string]string{"FLEETOPS_URL": url, "FLEETOPS_API_KEY": testKey}
	var out, errOut bytes.Buffer
	code := run(context.Background(), args, deps{
		getenv: func(k string) string { return env[k] },
		stdout: &out,
		stderr: &errOut,
		now:    clock.Now,
		sleep:  clock.Sleep,
	})
	if strings.Contains(out.String()+errOut.String(), testKey) {
		t.Fatalf("the API key was printed:\n%s%s", out.String(), errOut.String())
	}
	return result{code, out.String(), errOut.String()}
}

// fakeControlPlane answers like the FleetOps API and records the paths it was asked for.
type fakeControlPlane struct {
	mu    sync.Mutex
	paths []string
}

func (f *fakeControlPlane) serve(t *testing.T, handle func(path string, n int) (int, any)) *httptest.Server {
	t.Helper()
	counts := map[string]int{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+testKey {
			w.WriteHeader(http.StatusUnauthorized)
			fmt.Fprint(w, `{"detail":"invalid or missing API key"}`)
			return
		}
		f.mu.Lock()
		path := r.URL.EscapedPath()
		f.paths = append(f.paths, path)
		n := counts[path]
		counts[path]++
		f.mu.Unlock()
		status, body := handle(path, n)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		if s, ok := body.(string); ok {
			fmt.Fprint(w, s)
			return
		}
		_ = json.NewEncoder(w).Encode(body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func ptr(s string) *string { return &s }

func deployment(id, state, batch string, targets ...Target) map[string]any {
	return map[string]any{
		"id": id, "model": map[string]any{"name": "anomaly-detector", "version": 2}, "group": "line-a",
		"state": state, "reason": nil, "batch": batch, "quality": nil, "created_by": "operator",
		"created_at": t0.Add(-30 * time.Second).Format(time.RFC3339Nano), "targets": targets,
	}
}

func TestDevicesShowsHealthAndExitsOneWhenADeviceIsOffline(t *testing.T) {
	devices := []map[string]any{
		{"device_id": "edge-01", "group": "line-a", "online": true, "last_seen": "2026-03-02T07:59:57.5+00:00",
			"active": map[string]any{"name": "anomaly-detector", "version": 2}},
		{"device_id": "edge-02", "group": "line-a", "online": false, "last_seen": "2026-03-02T07:58:10Z",
			"active": map[string]any{"name": "anomaly-detector", "version": 1}},
		{"device_id": "edge-03", "group": "line-b", "online": false, "last_seen": nil, "active": nil},
	}
	var f fakeControlPlane
	srv := f.serve(t, func(string, int) (int, any) { return 200, devices })
	r := runWith(t, srv.URL, &fakeClock{t0}, "devices")

	if r.code != exitProblem {
		t.Fatalf("exit %d, want %d\n%s", r.code, exitProblem, r.stderr)
	}
	for _, want := range []string{
		"DEVICE   GROUP   STATUS   LAST SEEN  MODEL",
		"edge-01  line-a  online   2s ago     anomaly-detector:2",
		"edge-02  line-a  OFFLINE  1m ago     anomaly-detector:1",
		"edge-03  line-b  OFFLINE  never      -",
		"3 devices: 1 online, 2 offline (edge-02, edge-03)",
	} {
		if !strings.Contains(r.stdout, want) {
			t.Errorf("missing %q in\n%s", want, r.stdout)
		}
	}
	if f.paths[0] != "/api/v1/devices" {
		t.Errorf("asked for %v", f.paths)
	}
}

func TestDevicesJSONIsTheAPIsAnswerAndExitsZeroWhenAllOnline(t *testing.T) {
	devices := []map[string]any{{"device_id": "edge-01", "group": "line-a", "online": true, "last_seen": nil, "active": nil}}
	var f fakeControlPlane
	srv := f.serve(t, func(string, int) (int, any) { return 200, devices })
	r := runWith(t, srv.URL, &fakeClock{t0}, "devices", "--json")
	if r.code != exitOK {
		t.Fatalf("exit %d: %s", r.code, r.stderr)
	}
	var got []map[string]any
	if err := json.Unmarshal([]byte(r.stdout), &got); err != nil || len(got) != 1 || got[0]["device_id"] != "edge-01" {
		t.Fatalf("stdout is not the device list: %v\n%s", err, r.stdout)
	}
}

func TestRolloutShowsTheNewestDeploymentWithReasonAndErrors(t *testing.T) {
	newest := deployment("dep2", "ROLLED_BACK", "1/2",
		Target{DeviceID: "edge-01", Batch: 0, State: "ROLLED_BACK", Error: ptr("health check failed: inference error rate 100% > 5%")},
		Target{DeviceID: "edge-02", Batch: 1, State: "CANCELLED", Error: ptr("rollout stopped before this device")},
	)
	newest["reason"] = "edge-01: health check failed: inference error rate 100% > 5%"
	older := deployment("dep1", "COMPLETED", "2/2")
	var f fakeControlPlane
	srv := f.serve(t, func(string, int) (int, any) { return 200, []any{newest, older} })
	r := runWith(t, srv.URL, &fakeClock{t0}, "rollout")

	if r.code != exitProblem {
		t.Fatalf("exit %d, want %d: %s", r.code, exitProblem, r.stderr)
	}
	for _, want := range []string{
		"deployment dep2  anomaly-detector:2 to line-a, created 30s ago by operator",
		"state      ROLLED_BACK (batch 1/2)",
		"reason     edge-01: health check failed: inference error rate 100% > 5%",
		"edge-01  0      ROLLED_BACK  no        health check failed: inference error rate 100% > 5%",
		"edge-02  1      CANCELLED    no        rollout stopped before this device",
	} {
		if !strings.Contains(r.stdout, want) {
			t.Errorf("missing %q in\n%s", want, r.stdout)
		}
	}
}

func TestRolloutByIDEscapesItAndAcceptsFlagsAfterIt(t *testing.T) {
	var f fakeControlPlane
	srv := f.serve(t, func(string, int) (int, any) { return 200, deployment("a/b", "COMPLETED", "2/2") })
	r := runWith(t, srv.URL, &fakeClock{t0}, "rollout", "a/b", "--json")
	if r.code != exitOK {
		t.Fatalf("exit %d: %s", r.code, r.stderr)
	}
	if f.paths[0] != "/api/v1/deployments/a%2Fb" {
		t.Errorf("asked for %v", f.paths)
	}
	if !strings.HasPrefix(r.stdout, "{") {
		t.Errorf("not JSON:\n%s", r.stdout)
	}
}

func TestWaitFollowsTheRolloutUntilItIsRolledBack(t *testing.T) {
	steps := []map[string]any{
		deployment("dep2", "IN_PROGRESS", "1/2", Target{DeviceID: "edge-01", State: "DISTRIBUTING"}, Target{DeviceID: "edge-02", Batch: 1, State: "PENDING"}),
		deployment("dep2", "IN_PROGRESS", "1/2", Target{DeviceID: "edge-01", State: "DISTRIBUTING"}, Target{DeviceID: "edge-02", Batch: 1, State: "PENDING"}),
		deployment("dep2", "IN_PROGRESS", "1/2", Target{DeviceID: "edge-01", State: "ACTIVE"}, Target{DeviceID: "edge-02", Batch: 1, State: "PENDING"}),
		deployment("dep2", "ROLLING_BACK", "1/2", Target{DeviceID: "edge-01", State: "FAILED"}, Target{DeviceID: "edge-02", Batch: 1, State: "CANCELLED"}),
		deployment("dep2", "ROLLED_BACK", "1/2", Target{DeviceID: "edge-01", State: "ROLLED_BACK"}, Target{DeviceID: "edge-02", Batch: 1, State: "CANCELLED"}),
	}
	var f fakeControlPlane
	srv := f.serve(t, func(path string, n int) (int, any) {
		if path == "/api/v1/deployments" {
			return 200, []any{steps[0]}
		}
		return 200, steps[min(n+1, len(steps)-1)]
	})
	r := runWith(t, srv.URL, &fakeClock{t0}, "rollout", "--wait")

	if r.code != exitProblem {
		t.Fatalf("exit %d, want %d: %s", r.code, exitProblem, r.stderr)
	}
	wantLines := []string{
		"[  0s] IN_PROGRESS  batch 1/2  edge-01 DISTRIBUTING, edge-02 PENDING",
		"[  4s] IN_PROGRESS  batch 1/2  edge-01 ACTIVE, edge-02 PENDING",
		"[  6s] ROLLING_BACK  batch 1/2  edge-01 FAILED, edge-02 CANCELLED",
		"[  8s] ROLLED_BACK  batch 1/2  edge-01 ROLLED_BACK, edge-02 CANCELLED",
	}
	got := strings.Split(r.stdout, "\n")[:len(wantLines)]
	if strings.Join(got, "\n") != strings.Join(wantLines, "\n") {
		t.Errorf("progress lines:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(wantLines, "\n"))
	}
	if !strings.Contains(r.stdout, "state      ROLLED_BACK (batch 1/2)") {
		t.Errorf("no final summary:\n%s", r.stdout)
	}
	// The newest deployment is looked up once, then followed by its id.
	for _, p := range f.paths[1:] {
		if p != "/api/v1/deployments/dep2" {
			t.Fatalf("asked for %v", f.paths)
		}
	}
}

func TestWaitRetriesWhileTheControlPlaneIsDownAndExitsZeroOnCompleted(t *testing.T) {
	var f fakeControlPlane
	srv := f.serve(t, func(_ string, n int) (int, any) {
		if n < 2 {
			return 503, `{"detail":"restarting"}`
		}
		return 200, deployment("dep1", "COMPLETED", "2/2", Target{DeviceID: "edge-01", State: "ACTIVE", Verified: true})
	})
	r := runWith(t, srv.URL, &fakeClock{t0}, "rollout", "dep1", "--wait", "--interval", "1s")
	if r.code != exitOK {
		t.Fatalf("exit %d: %s%s", r.code, r.stdout, r.stderr)
	}
	if strings.Count(r.stdout, "retrying") != 1 || !strings.Contains(r.stdout, "HTTP 503") {
		t.Errorf("want one retry line naming the error:\n%s", r.stdout)
	}
	if !strings.Contains(r.stdout, "[  2s] COMPLETED  batch 2/2  edge-01 ACTIVE") {
		t.Errorf("missing the completed line:\n%s", r.stdout)
	}
}

func TestWaitGivesUpAfterTheTimeout(t *testing.T) {
	var f fakeControlPlane
	srv := f.serve(t, func(string, int) (int, any) { return 200, deployment("dep1", "IN_PROGRESS", "1/2") })
	clock := &fakeClock{t0}
	r := runWith(t, srv.URL, clock, "rollout", "dep1", "--wait", "--interval", "2s", "--timeout", "5s")
	if r.code != exitError || !strings.Contains(r.stderr, "gave up after 5s: deployment dep1 is still IN_PROGRESS") {
		t.Fatalf("exit %d, stderr %q", r.code, r.stderr)
	}
	if len(f.paths) != 4 || clock.now.Sub(t0) != 6*time.Second { // asked at 0, 2, 4 and 6 s
		t.Errorf("asked %d times, clock moved %s", len(f.paths), clock.now.Sub(t0))
	}
}

func TestWaitStopsAtOnceOnAWrongKeyOrUnknownID(t *testing.T) {
	var f fakeControlPlane
	srv := f.serve(t, func(string, int) (int, any) { return 404, `{"detail":"deployment not found"}` })
	r := runWith(t, srv.URL, &fakeClock{t0}, "rollout", "nope", "--wait")
	if r.code != exitError || !strings.Contains(r.stderr, "not found (HTTP 404): deployment not found") || len(f.paths) != 1 {
		t.Fatalf("exit %d after %d requests, stderr %q", r.code, len(f.paths), r.stderr)
	}

	env := map[string]string{"FLEETOPS_URL": srv.URL, "FLEETOPS_API_KEY": "wrong-key"}
	var out, errOut bytes.Buffer
	clock := &fakeClock{t0}
	code := run(context.Background(), []string{"rollout", "--wait"}, deps{
		getenv: func(k string) string { return env[k] }, stdout: &out, stderr: &errOut, now: clock.Now, sleep: clock.Sleep,
	})
	if code != exitError || !strings.Contains(errOut.String(), "refused the API key (HTTP 401): check FLEETOPS_API_KEY") {
		t.Fatalf("exit %d, stderr %q", code, errOut.String())
	}
	if strings.Contains(out.String()+errOut.String(), "wrong-key") {
		t.Error("the key was printed")
	}
}

func TestProblemsThatAreNotTheRollouts(t *testing.T) {
	var f fakeControlPlane
	empty := f.serve(t, func(string, int) (int, any) { return 200, []any{} })
	if r := runWith(t, empty.URL, &fakeClock{t0}, "rollout"); r.code != exitError || !strings.Contains(r.stderr, "no deployments yet") {
		t.Errorf("no deployments: exit %d, %q", r.code, r.stderr)
	}
	if r := runWith(t, empty.URL, &fakeClock{t0}, "devices"); r.code != exitOK || !strings.Contains(r.stdout, "no devices registered") {
		t.Errorf("no devices: exit %d, %q", r.code, r.stdout)
	}

	broken := f.serve(t, func(string, int) (int, any) { return 200, "<html>proxy error</html>" })
	if r := runWith(t, broken.URL, &fakeClock{t0}, "devices"); r.code != exitError || !strings.Contains(r.stderr, "not in the expected format") {
		t.Errorf("not JSON: exit %d, %q", r.code, r.stderr)
	}

	closed := httptest.NewServer(http.NotFoundHandler())
	url := closed.URL
	closed.Close()
	if r := runWith(t, url, &fakeClock{t0}, "devices"); r.code != exitError || !strings.Contains(r.stderr, "cannot reach the control plane at "+url) {
		t.Errorf("unreachable: exit %d, %q", r.code, r.stderr)
	}
}

func TestUsageMistakesExitTwo(t *testing.T) {
	for _, args := range [][]string{
		{},
		{"deploy"},
		{"devices", "--wait"},
		{"devices", "edge-01"},
		{"rollout", "a", "b"},
		{"rollout", "--interval", "0s", "--wait"},
		{"rollout", "--api-key", "x"},
	} {
		if r := runWith(t, "http://127.0.0.1:1", &fakeClock{t0}, args...); r.code != exitError || !strings.Contains(r.stderr, "usage: fleetstat") {
			t.Errorf("%v: exit %d, stderr %q", args, r.code, r.stderr)
		}
	}
	for _, url := range []string{"file:///etc/passwd", "127.0.0.1:18000", "http://"} {
		if r := runWith(t, url, &fakeClock{t0}, "devices"); r.code != exitError || !strings.Contains(r.stderr, "FLEETOPS_URL must be an http or https address") {
			t.Errorf("%s: exit %d, stderr %q", url, r.code, r.stderr)
		}
	}
	if r := runWith(t, "", &fakeClock{t0}, "--help"); r.code != exitOK || !strings.Contains(r.stdout, "FLEETOPS_API_KEY") {
		t.Errorf("--help: exit %d", r.code)
	}
}

func TestTimestampsAndAges(t *testing.T) {
	for _, s := range []string{`"2026-03-02T07:59:00Z"`, `"2026-03-02T08:59:00+01:00"`, `"2026-03-02T07:59:00"`, `"2026-03-02T07:58:59.876543"`} {
		var at APITime
		if err := at.UnmarshalJSON([]byte(s)); err != nil || ago(&at, t0) != "1m ago" {
			t.Errorf("%s: %v, %s", s, err, ago(&at, t0))
		}
	}
	var bad APITime
	if bad.UnmarshalJSON([]byte(`"yesterday"`)) == nil {
		t.Error("accepted a non-timestamp")
	}
	for d, want := range map[time.Duration]string{
		-time.Second: "just now", 59 * time.Second: "59s ago", 90 * time.Minute: "1h ago", 47 * time.Hour: "47h ago", 72 * time.Hour: "3d ago",
	} {
		at := APITime{t0.Add(-d)}
		if got := ago(&at, t0); got != want {
			t.Errorf("%s: %s, want %s", d, got, want)
		}
	}
}
