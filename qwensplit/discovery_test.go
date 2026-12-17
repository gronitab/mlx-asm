package main

import (
	"bufio"
	"errors"
	"strings"
	"testing"
)

// The form of dns-sd -L on macOS. It was written from that form in a Linux pod, and not captured:
// replace it with a real capture from a Mac (MLXASM-3).
const lookupOutput = `Lookup qwensplit-0a1b2c3d4e5f._qwensplit._tcp.local
DATE: ---Thu 17 Dec 2026---
23:40:01.123  ...STARTING...
23:40:01.456  qwensplit-0a1b2c3d4e5f._qwensplit._tcp.local. can be reached at Serving-Mac.local.:18112 (interface 14)
`

func TestBonjourAnswerIsRead(t *testing.T) {
	got, err := firstReached(bufio.NewScanner(strings.NewReader(lookupOutput)), "x")
	if err != nil || got != "Serving-Mac.local:18112" {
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
