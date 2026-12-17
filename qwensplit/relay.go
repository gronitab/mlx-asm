package main

import (
	"crypto/tls"
	"io"
	"log"
	"net"
	"time"
)

// The engines speak plain TCP, and the manager on each Mac carries it over TLS, so the engine
// stays as it is:
//
//	far engine -> 127.0.0.1:18111 -> TLS -> <lan>:18111 on the serving Mac -> its engine on 127.0.0.1

// relay accepts on ln, and joins each connection to a new one from dial.
func relay(ln net.Listener, dial func() (net.Conn, error)) {
	for {
		c, err := ln.Accept()
		if err != nil {
			return
		}
		go func() {
			if t, ok := c.(*tls.Conn); ok { // check the key before anything reaches the engine
				_ = t.SetDeadline(time.Now().Add(30 * time.Second))
				if err := t.Handshake(); err != nil {
					log.Printf("engine link from %s refused: %v", c.RemoteAddr(), err)
					_ = c.Close()
					return
				}
				_ = t.SetDeadline(time.Time{})
			}
			d, err := retry(dial)
			if err != nil {
				log.Printf("engine link: %v", err)
				_ = c.Close()
				return
			}
			pipe(c, d)
		}()
	}
}

// retry waits as long as the engine waits for the other engine.
func retry(dial func() (net.Conn, error)) (net.Conn, error) {
	var err error
	for end := time.Now().Add(2 * time.Minute); time.Now().Before(end); time.Sleep(100 * time.Millisecond) {
		var c net.Conn
		if c, err = dial(); err == nil {
			return c, nil
		}
	}
	return nil, err
}

// pipe copies both ways, and closes both when one side ends.
func pipe(a, b net.Conn) {
	done := make(chan struct{}, 2)
	cp := func(dst, src net.Conn) { _, _ = io.Copy(dst, src); done <- struct{}{} }
	go cp(a, b)
	go cp(b, a)
	<-done
	_ = a.Close()
	_ = b.Close()
	<-done
}

// freeLoopback is a port on 127.0.0.1 that nothing uses now, for the engine of the serving Mac.
func freeLoopback() (string, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return "", err
	}
	defer func() { _ = ln.Close() }()
	return ln.Addr().String(), nil
}
