package main

import (
	"bufio"
	"context"
	"fmt"
	"os/exec"
	"regexp"
	"strings"
	"time"
)

const service = "_qwensplit._tcp"

// finder finds a Mac on the network by its Bonjour name. dnssd is the real one; tests use a fake.
type finder interface {
	advertise(name, port string) (stop func(), err error)
	lookup(name string) (hostport string, err error)
}

// dnssd uses the dns-sd command that comes with macOS, so the manager needs no library for Bonjour.
type dnssd struct{}

func (dnssd) advertise(name, port string) (func(), error) {
	c := exec.Command("/usr/bin/dns-sd", "-R", name, service, "local", port)
	if err := c.Start(); err != nil {
		return nil, err
	}
	return func() { _ = c.Process.Kill(); _ = c.Wait() }, nil
}

func (dnssd) lookup(name string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	c := exec.CommandContext(ctx, "/usr/bin/dns-sd", "-L", name, service, "local")
	var stderr strings.Builder
	c.Stderr = &stderr
	out, err := c.StdoutPipe()
	if err != nil {
		return "", err
	}
	if err := c.Start(); err != nil {
		return "", err
	}
	hp, err := firstReached(bufio.NewScanner(out), name)
	timedOut := ctx.Err() != nil
	cancel()
	if werr := c.Wait(); err != nil && !timedOut { // dns-sd ended by itself: say why
		err = fmt.Errorf("%v: dns-sd %v %s", err, werr, strings.TrimSpace(stderr.String()))
	}
	return hp, err
}

var reached = regexp.MustCompile(` can be reached at (\S+):(\d+)`)

// firstReached reads dns-sd -L until it says where the Mac is. dns-sd runs until it is stopped.
func firstReached(s *bufio.Scanner, name string) (string, error) {
	for s.Scan() {
		if m := reached.FindStringSubmatch(s.Text()); m != nil {
			return strings.TrimSuffix(m[1], ".") + ":" + m[2], nil
		}
	}
	return "", fmt.Errorf("Bonjour does not find %s", name)
}
