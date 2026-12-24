// fleetstat shows FleetOps rollouts and device health from the control plane's management API.
// It only reads: it cannot start, change or roll back a rollout.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"syscall"
	"time"
)

const (
	exitOK      = 0 // all devices online, or the rollout completed or is still running
	exitProblem = 1 // a device is offline, or the rollout was rolled back or failed
	exitError   = 2 // wrong usage, wrong key, not found, unreachable or timed out

	defaultURL     = "http://127.0.0.1:18000"
	requestTimeout = 10 * time.Second
)

const usage = `usage: fleetstat <command> [flags]

commands:
  devices [--json]        device health: online, last heartbeat, active model
                          (exit 1 if any device is offline)
  rollout [id] [flags]    the newest deployment, or the one with this id
                          (exit 1 if it was rolled back or failed)
    --wait                follow it until it ends: exit 0 completed, 1 rolled back or failed
    --interval 2s         how often --wait asks the control plane
    --timeout 10m         how long --wait waits before giving up (exit 2)
    --json                print the control plane's JSON instead of a table

settings (environment):
  FLEETOPS_URL            control plane address (default http://127.0.0.1:18000)
  FLEETOPS_API_KEY        the management API key (never accepted as a flag)
`

// deps is everything run needs from the outside world, so tests can replace it.
type deps struct {
	getenv func(string) string
	stdout io.Writer
	stderr io.Writer
	now    func() time.Time
	sleep  func(context.Context, time.Duration) error
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	code := run(ctx, os.Args[1:], deps{
		getenv: os.Getenv,
		stdout: os.Stdout,
		stderr: os.Stderr,
		now:    time.Now,
		sleep:  sleep,
	})
	stop()
	os.Exit(code)
}

func sleep(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func run(ctx context.Context, args []string, d deps) int {
	if len(args) == 0 {
		fmt.Fprint(d.stderr, usage)
		return exitError
	}
	switch args[0] {
	case "-h", "--help", "help":
		fmt.Fprint(d.stdout, usage)
		return exitOK
	case "devices", "rollout":
	default:
		fmt.Fprintf(d.stderr, "fleetstat: unknown command %q\n\n%s", args[0], usage)
		return exitError
	}

	fs := flag.NewFlagSet("fleetstat "+args[0], flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	asJSON := fs.Bool("json", false, "")
	wait := fs.Bool("wait", false, "")
	interval := fs.Duration("interval", 2*time.Second, "")
	timeout := fs.Duration("timeout", 10*time.Minute, "")
	positional, err := parseInterleaved(fs, args[1:])
	if err == nil && args[0] == "devices" && (len(positional) > 0 || *wait || isSet(fs, "interval") || isSet(fs, "timeout")) {
		err = errors.New("devices takes only --json")
	}
	if err == nil && len(positional) > 1 {
		err = errors.New("rollout takes at most one deployment id")
	}
	if err == nil && (*interval <= 0 || *timeout <= 0) {
		err = errors.New("--interval and --timeout must be positive")
	}
	if err != nil {
		fmt.Fprintf(d.stderr, "fleetstat: %v\n\n%s", err, usage)
		return exitError
	}

	rawURL := d.getenv("FLEETOPS_URL")
	if rawURL == "" {
		rawURL = defaultURL
	}
	client, err := NewClient(rawURL, d.getenv("FLEETOPS_API_KEY"), requestTimeout)
	if err != nil {
		fmt.Fprintf(d.stderr, "fleetstat: %v\n", err)
		return exitError
	}

	if args[0] == "devices" {
		return devicesCommand(ctx, client, *asJSON, d)
	}
	id := ""
	if len(positional) == 1 {
		id = positional[0]
	}
	if *wait {
		return waitCommand(ctx, client, id, *interval, *timeout, *asJSON, d)
	}
	return rolloutCommand(ctx, client, id, *asJSON, d)
}

// parseInterleaved lets flags come before or after the deployment id.
func parseInterleaved(fs *flag.FlagSet, args []string) ([]string, error) {
	var positional []string
	for {
		if err := fs.Parse(args); err != nil {
			return nil, err
		}
		if fs.NArg() == 0 {
			return positional, nil
		}
		positional = append(positional, fs.Arg(0))
		args = fs.Args()[1:]
	}
}

func isSet(fs *flag.FlagSet, name string) bool {
	set := false
	fs.Visit(func(f *flag.Flag) { set = set || f.Name == name })
	return set
}

func devicesCommand(ctx context.Context, client *Client, asJSON bool, d deps) int {
	devices, raw, err := client.Devices(ctx)
	if err != nil {
		fmt.Fprintf(d.stderr, "fleetstat: %v\n", err)
		return exitError
	}
	offline := 0
	if asJSON {
		if err := printJSON(d.stdout, raw); err != nil {
			fmt.Fprintf(d.stderr, "fleetstat: %v\n", err)
			return exitError
		}
		for _, dev := range devices {
			if !dev.Online {
				offline++
			}
		}
	} else {
		offline = len(printDevices(d.stdout, devices, d.now()))
	}
	if offline > 0 {
		return exitProblem
	}
	return exitOK
}

func rolloutCommand(ctx context.Context, client *Client, id string, asJSON bool, d deps) int {
	dep, raw, err := client.Deployment(ctx, id)
	if err != nil {
		fmt.Fprintf(d.stderr, "fleetstat: %v\n", err)
		return exitError
	}
	return show(dep, raw, asJSON, d)
}

func show(dep *Deployment, raw []byte, asJSON bool, d deps) int {
	if asJSON {
		if err := printJSON(d.stdout, raw); err != nil {
			fmt.Fprintf(d.stderr, "fleetstat: %v\n", err)
			return exitError
		}
	} else {
		printDeployment(d.stdout, dep, d.now())
	}
	if dep.State == "ROLLED_BACK" || dep.State == "FAILED" {
		return exitProblem
	}
	return exitOK
}

// waitCommand follows one deployment until it reaches a final state. A control plane that does not
// answer for a moment (a restart, a network blip) is retried until the timeout; a wrong key or an
// unknown id is not, because waiting cannot fix them.
func waitCommand(ctx context.Context, client *Client, id string, interval, timeout time.Duration, asJSON bool, d deps) int {
	progressOut := d.stdout
	if asJSON {
		progressOut = d.stderr // keep stdout pure JSON
	}
	start := d.now()
	deadline := start.Add(timeout)
	last, lastState, unreachable := "", "", false
	for {
		dep, raw, err := client.Deployment(ctx, id)
		elapsed := int(d.now().Sub(start).Seconds())
		var permanent *apiError
		switch {
		case ctx.Err() != nil:
			fmt.Fprintln(d.stderr, "fleetstat: stopped")
			return exitError
		case errors.As(err, &permanent):
			fmt.Fprintf(d.stderr, "fleetstat: %v\n", err)
			return exitError
		case err != nil:
			if !unreachable {
				fmt.Fprintf(progressOut, "[%3ds] %v; retrying\n", elapsed, err)
				unreachable = true
			}
		default:
			unreachable = false
			id, lastState = dep.ID, dep.State // keep following this one even if a newer one starts
			if line := progress(dep); line != last {
				fmt.Fprintf(progressOut, "[%3ds] %s\n", elapsed, line)
				last = line
			}
			if finalStates[dep.State] {
				if !asJSON {
					fmt.Fprintln(d.stdout)
				}
				return show(dep, raw, asJSON, d)
			}
		}
		if !d.now().Before(deadline) {
			if lastState == "" {
				fmt.Fprintf(d.stderr, "fleetstat: gave up after %s: no answer from the control plane\n", timeout)
			} else {
				fmt.Fprintf(d.stderr, "fleetstat: gave up after %s: deployment %s is still %s\n", timeout, id, lastState)
			}
			return exitError
		}
		if err := d.sleep(ctx, interval); err != nil {
			fmt.Fprintln(d.stderr, "fleetstat: stopped")
			return exitError
		}
	}
}
