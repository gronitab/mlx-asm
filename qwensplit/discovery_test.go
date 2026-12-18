package main

import (
	"bufio"
	"errors"
	"net"
	"strings"
	"testing"
)

// dns-sd -L on the Mac mini, captured by make mac-mdns. Only the name of the Mac is changed.
const lookupOutput = `Lookup qwensplit-mactest3109._qwensplit._tcp.local
DATE: ---Fri 18 Dec 2026---
 0:44:44.159  ...STARTING...
 0:44:44.159  qwensplit-mactest3109._qwensplit._tcp.local. can be reached at Serving-Mac.local.:18212 (interface 16) Flags: 1
 0:44:44.159  qwensplit-mactest3109._qwensplit._tcp.local. can be reached at Serving-Mac.local.:18212 (interface 16) Flags: 1
 0:44:44.159  qwensplit-mactest3109._qwensplit._tcp.local. can be reached at Serving-Mac.local.:18212 (interface 16)
`

func TestBonjourAnswerIsRead(t *testing.T) {
	got, err := firstReached(bufio.NewScanner(strings.NewReader(lookupOutput)), "x")
	if err != nil || got != "Serving-Mac.local:18212" {
		t.Errorf("%q %v", got, err)
	}
	if _, err := firstReached(bufio.NewScanner(strings.NewReader("Lookup x\n")), "x"); err == nil {
		t.Error("no answer reads as an answer")
	}
}

func TestTheHelperFollowsBonjour(t *testing.T) {
	f := &fakeFinder{at: "Serving-Mac.local:18999"}
	w := newWorker("10.0.0.1:18112", "AAAA", newIdentity(t), f)
	w.locate()
	if w.host != "Serving-Mac.local" || w.port != "18999" || len(f.asked) != 1 || f.asked[0] != macName("AAAA") {
		t.Errorf("%s:%s, asked %v", w.host, w.port, f.asked)
	}
	f.at, f.err = "", errors.New("gone")
	w.locate()
	if w.host != "Serving-Mac.local" {
		t.Error("a Bonjour failure loses the address")
	}
}

// The engine link goes to the IP that the manager reached, and not to the name: the name of the
// serving Mac can also resolve to 127.0.0.1, where the helper's own relay listens.
func TestTheEngineLinkGoesWhereTheManagerWent(t *testing.T) {
	m, srv := newMini(t)
	_, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
	w := newWorker(net.JoinHostPort("localhost", port), m.id.pin, newIdentity(t), &fakeFinder{err: errors.New("no Bonjour here")})
	if got := w.engineAddr(); got != net.JoinHostPort("localhost", enginePort) {
		t.Fatalf("before any connection: %s", got)
	}
	res, err := w.do("GET", "/launcher", nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	_ = res.Body.Close()
	if got := w.engineAddr(); got != net.JoinHostPort("127.0.0.1", enginePort) {
		t.Errorf("the engine link goes to %s", got)
	}
}
