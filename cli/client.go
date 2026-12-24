package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"time"
)

// What the control plane's management API returns (src/fleetops/controlplane.py, engine.py).

type ModelRef struct {
	Name    string `json:"name"`
	Version int    `json:"version"`
}

func (m *ModelRef) String() string {
	if m == nil {
		return "-"
	}
	return fmt.Sprintf("%s:%d", m.Name, m.Version)
}

type Device struct {
	DeviceID string    `json:"device_id"`
	Group    string    `json:"group"`
	Online   bool      `json:"online"`
	LastSeen *APITime  `json:"last_seen"`
	Active   *ModelRef `json:"active"`
}

type Target struct {
	DeviceID string  `json:"device_id"`
	Batch    int     `json:"batch"`
	State    string  `json:"state"`
	Verified bool    `json:"verified"`
	Error    *string `json:"error"`
}

type Deployment struct {
	ID        string   `json:"id"`
	Model     ModelRef `json:"model"`
	Group     string   `json:"group"`
	State     string   `json:"state"`
	Reason    *string  `json:"reason"`
	Batch     string   `json:"batch"`
	CreatedBy string   `json:"created_by"`
	CreatedAt APITime  `json:"created_at"`
	Targets   []Target `json:"targets"`
}

// A deployment in one of these states will not change any more.
var finalStates = map[string]bool{"COMPLETED": true, "ROLLED_BACK": true, "FAILED": true}

// APITime reads the control plane's ISO 8601 timestamps; one without a zone is UTC.
type APITime struct{ time.Time }

func (t *APITime) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	for _, layout := range []string{time.RFC3339Nano, "2006-01-02T15:04:05.999999999"} {
		if parsed, err := time.Parse(layout, s); err == nil {
			t.Time = parsed.UTC()
			return nil
		}
	}
	return fmt.Errorf("not a timestamp: %q", s)
}

// apiError is a problem worth reporting as it is: no retry will fix it.
type apiError struct{ msg string }

func (e *apiError) Error() string { return e.msg }

const maxBody = 10 << 20 // the API never sends anywhere near this; a bigger answer is a mistake

type Client struct {
	base   *url.URL
	apiKey string
	http   *http.Client
}

func NewClient(rawURL, apiKey string, timeout time.Duration) (*Client, error) {
	base, err := url.Parse(rawURL)
	if err != nil || (base.Scheme != "http" && base.Scheme != "https") || base.Host == "" {
		return nil, errors.New("FLEETOPS_URL must be an http or https address, for example http://127.0.0.1:18000")
	}
	if apiKey == "" {
		return nil, errors.New("set FLEETOPS_API_KEY to the control plane's API key")
	}
	return &Client{base: base, apiKey: apiKey, http: &http.Client{Timeout: timeout}}, nil
}

// get fetches path and decodes it into out. It returns the raw JSON as well, for --json.
func (c *Client) get(ctx context.Context, path string, out any) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.base.JoinPath(path).String(), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+c.apiKey)
	req.Header.Set("Accept", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("cannot reach the control plane at %s", c.base.Redacted())
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxBody+1))
	if err != nil {
		return nil, fmt.Errorf("reading the control plane's answer: %w", err)
	}
	switch {
	case resp.StatusCode == http.StatusUnauthorized:
		return nil, &apiError{"the control plane refused the API key (HTTP 401): check FLEETOPS_API_KEY"}
	case resp.StatusCode == http.StatusNotFound:
		return nil, &apiError{"not found (HTTP 404): " + detail(body)}
	case resp.StatusCode >= 500:
		return nil, fmt.Errorf("the control plane failed (HTTP %d): %s", resp.StatusCode, detail(body))
	case resp.StatusCode != http.StatusOK:
		return nil, &apiError{fmt.Sprintf("the control plane answered HTTP %d: %s", resp.StatusCode, detail(body))}
	case len(body) > maxBody:
		return nil, &apiError{"the control plane's answer is too large"}
	}
	if err := json.Unmarshal(body, out); err != nil {
		return nil, &apiError{"the control plane's answer is not in the expected format: " + err.Error()}
	}
	return body, nil
}

// detail pulls FastAPI's {"detail": "..."} out of an error body.
func detail(body []byte) string {
	var e struct {
		Detail string `json:"detail"`
	}
	if json.Unmarshal(body, &e) == nil && e.Detail != "" {
		return e.Detail
	}
	return "no details"
}

func (c *Client) Devices(ctx context.Context) ([]Device, []byte, error) {
	var devices []Device
	raw, err := c.get(ctx, "/api/v1/devices", &devices)
	return devices, raw, err
}

// Deployment returns one deployment, or the newest one when id is empty.
func (c *Client) Deployment(ctx context.Context, id string) (*Deployment, []byte, error) {
	if id != "" {
		var dep Deployment
		raw, err := c.get(ctx, "/api/v1/deployments/"+url.PathEscape(id), &dep)
		if err != nil {
			return nil, nil, err
		}
		return &dep, raw, nil
	}
	var deps []json.RawMessage // newest first
	if _, err := c.get(ctx, "/api/v1/deployments", &deps); err != nil {
		return nil, nil, err
	}
	if len(deps) == 0 {
		return nil, nil, &apiError{"there are no deployments yet"}
	}
	var dep Deployment
	if err := json.Unmarshal(deps[0], &dep); err != nil {
		return nil, nil, &apiError{"the control plane's answer is not in the expected format: " + err.Error()}
	}
	return &dep, deps[0], nil
}
