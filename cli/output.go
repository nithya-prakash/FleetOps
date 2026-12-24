package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"text/tabwriter"
	"time"
)

// ago says how long before now t was, in the largest whole unit.
func ago(t *APITime, now time.Time) string {
	if t == nil {
		return "never"
	}
	d := now.Sub(t.Time)
	switch {
	case d < 0:
		return "just now" // clocks a little apart
	case d < time.Minute:
		return fmt.Sprintf("%ds ago", int(d.Seconds()))
	case d < time.Hour:
		return fmt.Sprintf("%dm ago", int(d.Minutes()))
	case d < 48*time.Hour:
		return fmt.Sprintf("%dh ago", int(d.Hours()))
	default:
		return fmt.Sprintf("%dd ago", int(d.Hours()/24))
	}
}

func printDevices(w io.Writer, devices []Device, now time.Time) (offline []string) {
	if len(devices) == 0 {
		fmt.Fprintln(w, "no devices registered")
		return nil
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "DEVICE\tGROUP\tSTATUS\tLAST SEEN\tMODEL")
	for _, d := range devices {
		status := "online"
		if !d.Online {
			status = "OFFLINE"
			offline = append(offline, d.DeviceID)
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n", d.DeviceID, d.Group, status, ago(d.LastSeen, now), d.Active)
	}
	tw.Flush()
	summary := fmt.Sprintf("%d devices: %d online", len(devices), len(devices)-len(offline))
	if len(offline) > 0 {
		summary += fmt.Sprintf(", %d offline (%s)", len(offline), strings.Join(offline, ", "))
	}
	fmt.Fprintln(w, summary)
	return offline
}

func printDeployment(w io.Writer, dep *Deployment, now time.Time) {
	fmt.Fprintf(w, "deployment %s  %s to %s, created %s by %s\n",
		dep.ID, dep.Model.String(), dep.Group, ago(&dep.CreatedAt, now), dep.CreatedBy)
	fmt.Fprintf(w, "state      %s (batch %s)\n", dep.State, dep.Batch)
	if dep.Reason != nil && *dep.Reason != "" {
		fmt.Fprintf(w, "reason     %s\n", *dep.Reason)
	}
	if len(dep.Targets) == 0 {
		return
	}
	fmt.Fprintln(w)
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "DEVICE\tBATCH\tSTATE\tVERIFIED\tERROR")
	for _, t := range dep.Targets {
		verified, errText := "no", "-"
		if t.Verified {
			verified = "yes"
		}
		if t.Error != nil && *t.Error != "" {
			errText = *t.Error
		}
		fmt.Fprintf(tw, "%s\t%d\t%s\t%s\t%s\n", t.DeviceID, t.Batch, t.State, verified, errText)
	}
	tw.Flush()
}

// progress is one line for --wait: it changes whenever the deployment or any device moves on.
func progress(dep *Deployment) string {
	parts := make([]string, len(dep.Targets))
	for i, t := range dep.Targets {
		parts[i] = t.DeviceID + " " + t.State
	}
	return fmt.Sprintf("%s  batch %s  %s", dep.State, dep.Batch, strings.Join(parts, ", "))
}

func printJSON(w io.Writer, raw []byte) error {
	var out bytes.Buffer
	if err := json.Indent(&out, raw, "", "  "); err != nil {
		return err
	}
	out.WriteByte('\n')
	_, err := w.Write(out.Bytes())
	return err
}
