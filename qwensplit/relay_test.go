package main

import (
	"bytes"
	"crypto/tls"
	"io"
	"net"
	"strings"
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
	engines := listen(t)(tls.Listen("tcp", "127.0.0.1:0", m.id.server(m.firstOnly)))
	go relay(engines, func() (net.Conn, error) { return net.Dial("tcp", m.engineAt) })
	local := listen(t)(net.Listen("tcp", "127.0.0.1:0"))
	go relay(local, func() (net.Conn, error) { return tls.Dial("tcp", engines.Addr().String(), helper.client(m.id.pin)) })
	return local.Addr().String()
}

// runsFirst makes the Mac with this pin the only helper of a running chain: it runs layers 20-39.
func runsFirst(m *mini, pin string) {
	m.want = share{Layer: 20}
	m.helpers = map[string]*helper{pin: {Pin: pin, part: share{Layer: 20, End: layers}}}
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
	runsFirst(m, partner.pin)

	c, err := net.Dial("tcp", link(t, m, partner))
	if err != nil {
		t.Fatal(err)
	}
	if got := step(t, c); got[0] != 7 {
		t.Errorf("the step came back as %v", got[:4])
	}
	_ = c.Close()

	runsFirst(m, stranger.pin) // even a Mac that joined must be paired
	engines := listen(t)(tls.Listen("tcp", "127.0.0.1:0", m.id.server(m.firstOnly)))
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
		runsFirst(m, helper.pin)
		run(b, link(b, m, helper))
	})
}

// engineEnv reads one setting from what links gives the engine.
func engineEnv(env []string, key string) string {
	for _, e := range env {
		if v, ok := strings.CutPrefix(e, key+"="); ok {
			return v
		}
	}
	return ""
}

// Three Macs on loopback addresses, with the managers' real links (MLXASM-6): the controller's
// engine sends a step, the middle adds one to each byte and passes it on, the last adds one and
// answers, and the middle passes the answer back.
func TestTheChainCarriesTheStep(t *testing.T) {
	for _, ip := range []string{"127.0.0.2", "127.0.0.3"} {
		ln, err := net.Listen("tcp", ip+":0")
		if err != nil {
			t.Skipf("this host has no %s: %v", ip, err)
		}
		_ = ln.Close()
	}
	free := listen(t)(net.Listen("tcp", "127.0.0.1:0"))
	port := free.Addr().(*net.TCPAddr).Port
	_ = free.Close()
	old := enginePort
	enginePort = itoa(port)
	t.Cleanup(func() { enginePort = old })

	m, _ := newMini(t)
	near := listen(t)(net.Listen("tcp", "127.0.0.1:0"))
	m.lan, m.engineAt = "127.0.0.1", near.Addr().String()
	a, b, stranger := newIdentity(t), newIdentity(t), newIdentity(t)
	pairNow(t, m, a.pin, b.pin)
	ha, hb := &helper{Pin: a.pin, At: "127.0.0.2"}, &helper{Pin: b.pin, At: "127.0.0.3"}
	ha.part, hb.part = share{Layer: 10, End: 35}, share{Layer: 35, End: layers}
	wire([]*helper{ha, hb})
	m.want, m.helpers = share{Layer: 10}, map[string]*helper{a.pin: ha, b.pin: hb}
	listen(t)(m.engineLink())

	worker := func(id *identity, ip string) *worker {
		w := newWorker("127.0.0.1:1", m.id.pin, id, &fakeFinder{})
		w.reached.Store("127.0.0.1")
		w.local.Store(ip)
		loop := listen(t)(net.Listen("tcp", "127.0.0.1:0"))
		w.loop = loop.Addr().String()
		_ = loop.Close()
		return w
	}
	envA, stopA, err := worker(a, "127.0.0.2").links(ha.part)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(stopA)
	envB, stopB, err := worker(b, "127.0.0.3").links(hb.part)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(stopB)
	if engineEnv(envA, "MLXASM_SPLIT_LAYER") != "35" || engineEnv(envB, "MLXASM_SPLIT_LISTEN") != "" {
		t.Fatalf("the engine settings: %v and %v", envA, envB)
	}

	plus := func(c net.Conn, buf []byte) error {
		if _, err := io.ReadFull(c, buf); err != nil {
			return err
		}
		for i := range buf {
			buf[i]++
		}
		return nil
	}
	go func() { // the middle engine: it waits for the next Mac, then links to the one before
		down, err := listen(t)(net.Listen("tcp", engineEnv(envA, "MLXASM_SPLIT_LISTEN"))).Accept()
		if err != nil {
			return
		}
		up, err := net.Dial("tcp", engineEnv(envA, "MLXASM_SPLIT_CONNECT"))
		if err != nil {
			return
		}
		buf := make([]byte, 8)
		for plus(up, buf) == nil {
			_, _ = down.Write(buf)
			_, _ = io.ReadFull(down, buf)
			_, _ = up.Write(buf)
		}
	}()
	go func() { // the last engine
		up, err := net.Dial("tcp", engineEnv(envB, "MLXASM_SPLIT_CONNECT"))
		if err != nil {
			return
		}
		buf := make([]byte, 8)
		for plus(up, buf) == nil {
			_, _ = up.Write(buf)
		}
	}()
	_ = near.(*net.TCPListener).SetDeadline(time.Now().Add(20 * time.Second)) // a broken chain fails, and does not hang
	c, err := near.Accept()
	if err != nil {
		t.Fatal(err)
	}
	_ = c.SetDeadline(time.Now().Add(20 * time.Second))
	if _, err := c.Write(bytes.Repeat([]byte{7}, 8)); err != nil {
		t.Fatal(err)
	}
	got := make([]byte, 8)
	if _, err := io.ReadFull(c, got); err != nil || got[0] != 9 || got[7] != 9 {
		t.Fatalf("the step came back as %v: %v", got, err)
	}

	s, err := tls.Dial("tcp", "127.0.0.2:"+enginePort, stranger.client(a.pin)) // only the next Mac reaches the middle
	if err == nil {
		_ = s.SetDeadline(time.Now().Add(2 * time.Second))
		_, _ = s.Write([]byte("x"))
		_, err = s.Read(make([]byte, 1))
		_ = s.Close()
	}
	if err == nil {
		t.Error("the middle's engine link let another Mac through")
	}
}
