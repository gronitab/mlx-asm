package main

import (
	"net/http/httptest"
	"strings"
	"testing"
)

// Found in a rehearsal on 2026-12-17: a second worker, which had no share in the work, kept
// reporting. The mini took that for a sign of life of the worker that was gone.
func TestOnlyThePartnerCountsAsAlive(t *testing.T) {
	m := &mini{token: "k", partner: "a1"}
	say := func(id string) {
		r := httptest.NewRequest("POST", "/report", strings.NewReader(`{"ID":"`+id+`","Log":""}`))
		r.Header.Set("Authorization", "Bearer k")
		m.handler().ServeHTTP(httptest.NewRecorder(), r)
	}
	for _, id := range []string{"b2", ""} {
		if say(id); !m.lastSeen.IsZero() {
			t.Errorf("a report from %q counts as the partner", id)
		}
	}
	if say("a1"); m.lastSeen.IsZero() {
		t.Error("the partner is not heard")
	}
}
