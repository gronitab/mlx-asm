package main

import (
	"bytes"
	"crypto/tls"
	"io"
	"net"
	"sync/atomic"
	"testing"
	"time"
)

// A step of the engine: the near side sends the hidden state of 4 tokens (4 x 8192 floats) and
// gets about 4 KiB back. See src/metal/split.h.
const stepUp, stepDown = 4 * 8192 * 4, 4 << 10

// fakeEngine answers each step, like the far engine. It counts its connections.
func fakeEngine(t testing.TB) (string, *atomic.Int32) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	var n atomic.Int32
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			n.Add(1)
			go func() {
				defer func() { _ = c.Close() }()
				in, out := make([]byte, stepUp), make([]byte, stepDown)
				for {
					if _, err := io.ReadFull(c, in); err != nil {
						return
					}
					copy(out, in)
					if _, err := c.Write(out); err != nil {
						return
					}
				}
			}()
		}
	}()
	return ln.Addr().String(), &n
}

func listen(t testing.TB) func(net.Listener, error) net.Listener {
	return func(ln net.Listener, err error) net.Listener {
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = ln.Close() })
		return ln
	}
}

// link builds both relays as the two Macs run them, and returns where the near engine connects.
// Here the near engine runs on the helping Mac's side of the chain; the bytes take the same path.
func link(t testing.TB, m *mini, helper *identity) string {
	engines := listen(t)(tls.Listen("tcp", "127.0.0.1:0", m.id.server(m.partnerOnly)))
	go relay(engines, func() (net.Conn, error) { return net.Dial("tcp", m.engineAt) })
	local := listen(t)(net.Listen("tcp", "127.0.0.1:0"))
	go relay(local, func() (net.Conn, error) { return tls.Dial("tcp", engines.Addr().String(), helper.client(m.id.pin)) })
	return local.Addr().String()
}

func step(t testing.TB, c net.Conn) []byte {
	up := bytes.Repeat([]byte{7}, stepUp)
	if _, err := c.Write(up); err != nil {
		t.Fatal(err)
	}
	down := make([]byte, stepDown)
	if _, err := io.ReadFull(c, down); err != nil {
		t.Fatal(err)
	}
	return down
}

func TestOnlyThePartnerReachesTheEngine(t *testing.T) {
	m, _ := newMini(t)
	var engine *atomic.Int32
	m.engineAt, engine = fakeEngine(t)
	partner, stranger := newIdentity(t), newIdentity(t)
	pairNow(t, m, partner.pin)
	m.partnerPin = partner.pin

	c, err := net.Dial("tcp", link(t, m, partner))
	if err != nil {
		t.Fatal(err)
	}
	if got := step(t, c); got[0] != 7 {
		t.Errorf("the step came back as %v", got[:4])
	}
	_ = c.Close()

	m.partnerPin = stranger.pin // even a Mac that joined must be paired
	engines := listen(t)(tls.Listen("tcp", "127.0.0.1:0", m.id.server(m.partnerOnly)))
	go relay(engines, func() (net.Conn, error) { return net.Dial("tcp", m.engineAt) })
	for _, who := range []*identity{stranger, partner} { // and a paired Mac must be the one that joined
		s, err := tls.Dial("tcp", engines.Addr().String(), who.client(m.id.pin))
		if err == nil {
			_ = s.SetDeadline(time.Now().Add(2 * time.Second)) // a refused link ends; one let through waits
			_, _ = s.Write([]byte("x"))
			_, err = s.Read(make([]byte, 1))
			_ = s.Close()
		}
		if err == nil {
			t.Error("the engine link let a Mac through")
		}
	}
	if n := engine.Load(); n != 1 {
		t.Errorf("the engine saw %d connections, and only the partner's should reach it", n)
	}
}

// go test -run x -bench RoundTrip -benchtime 2000x
func BenchmarkRoundTrip(b *testing.B) {
	run := func(b *testing.B, at string) {
		c, err := net.Dial("tcp", at)
		if err != nil {
			b.Fatal(err)
		}
		defer func() { _ = c.Close() }()
		step(b, c)
		b.SetBytes(stepUp + stepDown)
		b.ResetTimer()
		for range b.N {
			step(b, c)
		}
	}
	b.Run("plain", func(b *testing.B) {
		at, _ := fakeEngine(b)
		run(b, at)
	})
	b.Run("tls-relay", func(b *testing.B) {
		m, _ := newMini(b)
		m.engineAt, _ = fakeEngine(b)
		helper := newIdentity(b)
		pairNow(b, m, helper.pin)
		m.partnerPin = helper.pin
		run(b, link(b, m, helper))
	})
}
