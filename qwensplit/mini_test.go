package main

import (
	"crypto/tls"
	"crypto/x509"
	"net/http/httptest"
	"strings"
	"testing"
)

// Found in a rehearsal on 2026-12-17: a second worker, which had no share in the work, kept
// reporting. The mini took that for a sign of life of the worker that was gone.
func TestOnlyThePartnerCountsAsAlive(t *testing.T) {
	m, _ := newMini(t)
	m.partner = "a1"
	helper := newIdentity(t)
	pairNow(t, m, helper.pin)
	say := func(id string) {
		r := httptest.NewRequest("POST", "/report", strings.NewReader(`{"ID":"`+id+`","Log":""}`))
		r.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{helper.cert.Leaf}}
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
