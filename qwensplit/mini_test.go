package main

import (
	"bytes"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// as sends a request to the mini from the Mac with this key.
func as(m *mini, who *identity, from, path string, body any) *httptest.ResponseRecorder {
	b, _ := json.Marshal(body)
	r := httptest.NewRequest("POST", path, bytes.NewReader(b))
	r.RemoteAddr = from
	r.TLS = &tls.ConnectionState{PeerCertificates: []*x509.Certificate{who.cert.Leaf}}
	w := httptest.NewRecorder()
	m.handler().ServeHTTP(w, r)
	return w
}

// Found in a rehearsal on 2026-12-17: a second worker, which had no share in the work, kept
// reporting. The mini took that for a sign of life of the worker that was gone.
func TestOnlyTheHelpersOwnRunCountsAsAlive(t *testing.T) {
	m, _ := newMini(t)
	me, other := newIdentity(t), newIdentity(t)
	pairNow(t, m, me.pin, other.pin)
	m.helpers = map[string]*helper{me.pin: {ID: "a1", Pin: me.pin}}
	say := func(who *identity, id string) { as(m, who, "10.0.0.2:1", "/report", report{ID: id}) }
	say(me, "b2")
	say(me, "")
	say(other, "a1")
	if !m.helpers[me.pin].seen.IsZero() {
		t.Error("a report of another run or another Mac counts for the helper")
	}
	if say(me, "a1"); m.helpers[me.pin].seen.IsZero() {
		t.Error("the helper is not heard")
	}
}

// Found by make mac-smoke on 2026-12-18: with too little memory for the model, the mini said every
// five seconds that the other Mac was silent, and stopped and measured again each time.
func TestNoEngineIsNoLostHelper(t *testing.T) {
	m, _ := newMini(t)
	m.helpers = map[string]*helper{"p": {Pin: "p", part: share{Layer: 30, End: layers}}}
	for _, c := range []struct {
		layer int
		lost  bool
	}{{0, false}, {layers, true}, {30, true}} {
		m.want = share{Layer: c.layer}
		if got := m.helperLost(); got != c.lost {
			t.Errorf("layer %d: lost is %v", c.layer, got)
		}
	}
	m.helpers["p"].part.Layer = layers
	if m.helperLost() {
		t.Error("a helper without a part is lost")
	}
}

func TestWireLinksEachHelperToTheNext(t *testing.T) {
	c := []*helper{{Pin: "a", At: "10.0.0.2"}, {Pin: "b", At: "10.0.0.3"}, {Pin: "c", At: "10.0.0.4"}}
	wire(c)
	want := []share{{DownPin: "b"}, {Up: "10.0.0.2", UpPin: "a", DownPin: "c"}, {Up: "10.0.0.3", UpPin: "b"}}
	for i, h := range c {
		if h.part != want[i] {
			t.Errorf("helper %d: %+v, and not %+v", i, h.part, want[i])
		}
	}
	wire(c[:1]) // with two Macs, the helper links to the controller only, as before MLXASM-6
	if c[0].part != (share{}) {
		t.Errorf("one helper: %+v", c[0].part)
	}
}

// standIn is an engine that sleeps.
func standIn(t *testing.T, m *mini) {
	m.src = t.TempDir()
	t.Cleanup(func() { // end the engine, and keep a late recover from starting another one
		m.mu.Lock()
		m.end()
		m.stop = make(chan struct{})
		m.mu.Unlock()
	})
	if err := os.MkdirAll(filepath.Join(m.src, "build"), 0o755); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\nif [ -n \"$MLXASM_SPLIT_PLAN\" ]; then echo \"x 0 1\"; exit 0; fi\nexec sleep 600\n"
	if err := os.WriteFile(filepath.Join(m.src, "build", "mlx-asm"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
}

// Three helpers and the controller, through the handler: the plan, the waiting, the chain, the
// helper that is not needed, and the loss of one.
func TestAChainOfMacs(t *testing.T) {
	m, _ := newMini(t)
	standIn(t, m)
	p := precisions[4]
	per := p.experts + p.dense
	m.bits, m.engineAt, m.measure = 4, "127.0.0.1:1", func() int { return p.miniFixed + 10*per } // room for 10 layers
	a, b, c := newIdentity(t), newIdentity(t), newIdentity(t)
	pairNow(t, m, a.pin, b.pin, c.pin)
	join := func(who *identity, from string, mib int) share {
		w := as(m, who, from, "/join", joinRequest{Protocol: protocol, ID: from, BudgetMiB: mib})
		var rep joinReply
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &rep) != nil {
			t.Fatalf("join: %d %s", w.Code, w.Body)
		}
		return rep.Share
	}
	ready := func(who *identity, s share) int { return as(m, who, "x:1", "/ready", s).Code }

	first := join(a, "10.0.0.2:5000", p.farFixed+25*per)
	if first.Layer != 11 || first.End != layers || first.Up != "" || first.DownPin != "" {
		t.Fatalf("one helper: %+v", first)
	}
	sb := join(b, "10.0.0.3:5000", p.farFixed+8*per)
	if code := ready(a, first); code != http.StatusConflict {
		t.Errorf("a ready with the old plan: %d", code)
	}
	sa := join(a, "10.0.0.2:5001", p.farFixed+25*per)
	if sa.Layer != 10 || sa.End != 35 || sa.DownPin != b.pin || sb.Layer != 35 || sb.End != layers || sb.Up != "10.0.0.2" || sb.UpPin != a.pin {
		t.Fatalf("two helpers: %+v and %+v", sa, sb)
	}
	if code := ready(b, sb); code != http.StatusAccepted {
		t.Errorf("the last helper is ready before the first: %d", code)
	}
	if m.want.Layer != layers {
		t.Errorf("the chain started before all were ready: %+v", m.want)
	}
	if code := ready(a, sa); code != http.StatusOK || m.want.Layer != 10 {
		t.Fatalf("all are ready: %d, %+v", code, m.want)
	}
	if code := ready(b, sb); code != http.StatusOK {
		t.Errorf("the chain runs, and the last helper asks again: %d", code)
	}
	if m.firstOnly(a.pin) != nil || m.firstOnly(b.pin) == nil {
		t.Error("only the first helper may reach the engine of the controller")
	}
	var l live
	if b, _ := os.ReadFile(filepath.Join(m.state, "live.json")); json.Unmarshal(b, &l) != nil || len(l.Helpers) != 2 || l.Helpers[0].At != "10.0.0.2" || l.Helpers[1].Layer != 35 || !strings.Contains(l.Doing, "2 other Macs") {
		t.Errorf("the app sees %+v", l)
	}

	m.mu.Lock()
	running := m.stop
	m.mu.Unlock()
	if s := join(c, "10.0.0.4:5000", p.farFixed+5*per); s.Layer != layers {
		t.Errorf("a helper that the model does not need gets %+v", s)
	}
	if m.stop != running || m.want.Layer != 10 {
		t.Error("a helper that is not needed stopped the chain")
	}

	m.mu.Lock()
	m.helpers[b.pin].seen = time.Now().Add(-time.Minute)
	m.mu.Unlock()
	if !m.helperLost() {
		t.Fatal("a silent helper is not lost")
	}
	m.change(m.fallBack)
	if m.want.Layer != layers || ready(a, sa) != http.StatusConflict {
		t.Errorf("without the last helper, the controller must go on alone, and the first must join again: %+v", m.want)
	}
	if again := join(a, "10.0.0.2:5002", p.farFixed+25*per); again.Layer != 10 || again.DownPin != c.pin {
		t.Errorf("the rest join again, and the helper that was not needed takes the place: %+v", again)
	}
}
