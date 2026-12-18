package main

// Tests that need macOS itself: Bonjour, the curl of macOS and the sandbox of the launcher.
// They run only with QWEN_MAC_NET=1 (make mac-mdns, mac-tls, mac-sandbox), on test ports
// that the live service does not use. They write what macOS printed to ../mac-*.txt.

import (
	"context"
	"crypto/tls"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"
)

var (
	testEnginePort = testPort("QWEN_TEST_ENGINE_PORT", "18211") // in place of 18111
	testWebPort    = testPort("QWEN_TEST_WEB_PORT", "18212")    // in place of 18112
	testOtherPort  = testPort("QWEN_TEST_OTHER_PORT", "18213")  // a port that the sandbox refuses
)

func macNet(t *testing.T) {
	if os.Getenv("QWEN_MAC_NET") != "1" {
		t.Skip("QWEN_MAC_NET=1 runs it")
	}
}

func capture(t *testing.T, name, text string) {
	if err := os.WriteFile(filepath.Join("..", name), []byte(text), 0o644); err != nil {
		t.Error(err)
	}
}

// run runs a command that never ends by itself for d, and returns what it printed.
func run(d time.Duration, name string, args ...string) string {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	defer cancel()
	out, _ := exec.CommandContext(ctx, name, args...).CombinedOutput()
	return string(out)
}

func TestBonjourForReal(t *testing.T) {
	macNet(t)
	name := fmt.Sprintf("qwensplit-mactest%d", os.Getpid())
	stop, err := dnssd{}.advertise(name, testWebPort)
	if err != nil {
		t.Fatal(err)
	}
	defer stop()
	time.Sleep(2 * time.Second)
	raw := run(4*time.Second, "/usr/bin/dns-sd", "-L", name, service, "local")
	capture(t, "mac-mdns-lookup.txt", raw)
	capture(t, "mac-mdns-register.txt", run(3*time.Second, "/usr/bin/dns-sd", "-R", name+"-r", service, "local", testWebPort))
	hp, err := dnssd{}.lookup(name)
	if err != nil {
		t.Fatalf("%v\n%s", err, raw)
	}
	if _, p, _ := net.SplitHostPort(hp); p != testWebPort {
		t.Errorf("found %s", hp)
	}
	t.Logf("Bonjour finds %s at %s", name, hp)
}

// startMini serves the handler with TLS on 127.0.0.1:port, as run() does on the LAN address.
func startMini(t *testing.T, port string) *mini {
	dir := t.TempDir()
	id, err := loadIdentity(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "qwensplit"), []byte("the program\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	m := &mini{lan: "127.0.0.1", state: dir, dist: dir, id: id, book: &peers{dir: dir}}
	ln, err := net.Listen("tcp", "127.0.0.1:"+port)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	go func() { _ = http.Serve(tls.NewListener(ln, id.server(nil)), m.handler()) }()
	return m
}

func TestCurlChecksThePin(t *testing.T) {
	macNet(t)
	m := startMini(t, testWebPort)
	base := "https://127.0.0.1:" + testWebPort
	var log strings.Builder
	curl := func(pin, path string) (string, error) {
		out, err := exec.Command("/usr/bin/curl", "-fsSk", "--pinnedpubkey", "sha256//"+pin, base+path).CombinedOutput()
		fmt.Fprintf(&log, "$ curl -fsSk --pinnedpubkey sha256//<pin> %s%s\nexit: %v\n%s\n", base, path, err, out)
		return string(out), err
	}
	capture(t, "mac-tls-curl-version.txt", run(5*time.Second, "/usr/bin/curl", "--version"))
	if out, err := curl(m.id.pin, "/launcher"); err != nil || !strings.Contains(out, `QWEN_PIN="`+m.id.pin+`"`) {
		t.Errorf("the launcher: %v\n%s", err, out)
	}
	if out, err := curl(m.id.pin, "/worker"); err != nil || out != "the program\n" {
		t.Errorf("the program: %v %q", err, out)
	}
	if _, err := curl(newIdentity(t).pin, "/launcher"); err == nil {
		t.Error("curl accepts a Mac with another key")
	}
	if out, err := curl(m.id.pin, "/bundle.tar"); err == nil {
		t.Errorf("curl without a key gets the bundle: %q", out)
	}
	// The server takes TLS 1.3 only, so a curl that gets the launcher spoke TLS 1.3.
	verbose := run(5*time.Second, "/usr/bin/curl", "-vsk", "-o", "/dev/null", "--pinnedpubkey", "sha256//"+m.id.pin, base+"/launcher")
	for _, l := range strings.Split(verbose, "\n") {
		if strings.Contains(l, "TLS") || strings.Contains(l, "SSL") {
			fmt.Fprintln(&log, l)
		}
	}
	capture(t, "mac-tls.txt", log.String())
}

// The launcher's sandbox, with the test ports in place of the real ones.
func testProfile(t *testing.T) string {
	m := regexp.MustCompile(`(?s)-p '\n(.*?)\n' /bin/sh`).FindStringSubmatch(launcher)
	if m == nil {
		t.Fatal("no sandbox profile in launcher.sh")
	}
	return strings.NewReplacer(":18111\"", ":"+testEnginePort+"\"", ":18112\"", ":"+testWebPort+"\"").Replace(m[1])
}

func TestSandboxAllowsWhatTheWorkerNeeds(t *testing.T) {
	macNet(t)
	name := fmt.Sprintf("qwensplit-sandbox%d", os.Getpid())
	stop, err := dnssd{}.advertise(name, testWebPort)
	if err != nil {
		t.Fatal(err)
	}
	defer stop()
	for _, p := range []string{testWebPort, testOtherPort} {
		ln, err := net.Listen("tcp", "127.0.0.1:"+p)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = ln.Close() }()
		go func() {
			for {
				c, err := ln.Accept()
				if err != nil {
					return
				}
				_ = c.Close()
			}
		}()
	}
	dir, _ := filepath.EvalSymlinks(t.TempDir())
	self, _ := os.Executable()
	b, err := os.ReadFile(self)
	if err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(dir, "helper")
	if err := os.WriteFile(bin, b, 0o755); err != nil {
		t.Fatal(err)
	}
	time.Sleep(2 * time.Second)
	c := exec.Command("/usr/bin/env", "-i", "HOME="+dir, "TMPDIR="+dir, "PATH=/usr/bin:/bin", "QWEN_SANDBOX_HELPER="+name,
		"QWEN_TEST_ENGINE_PORT="+testEnginePort, "QWEN_TEST_WEB_PORT="+testWebPort, "QWEN_TEST_OTHER_PORT="+testOtherPort,
		"/usr/bin/sandbox-exec", "-D", "DIR="+dir, "-p", testProfile(t), bin, "-test.run", "^TestSandboxHelper$", "-test.v", "-test.count=1")
	c.Dir = dir
	out, err := c.CombinedOutput()
	capture(t, "mac-sandbox.txt", fmt.Sprintf("exit: %v\n%s", err, out))
	if err != nil || !strings.Contains(string(out), "--- PASS: TestSandboxHelper") {
		t.Errorf("inside the sandbox: %v\n%s", err, out)
	}
}

// lanIP is an IPv4 address of this Mac that is not loopback.
func lanIP() string {
	addrs, _ := net.InterfaceAddrs()
	for _, a := range addrs {
		if n, ok := a.(*net.IPNet); ok && n.IP.To4() != nil && !n.IP.IsLoopback() && !n.IP.IsLinkLocalUnicast() {
			return n.IP.String()
		}
	}
	return ""
}

// TestSandboxHelper runs inside the sandbox, started by the test above.
func TestSandboxHelper(t *testing.T) {
	name := os.Getenv("QWEN_SANDBOX_HELPER")
	if name == "" {
		t.Skip("the sandbox test starts it")
	}
	ln, err := net.Listen("tcp", "127.0.0.1:"+testEnginePort)
	if err != nil {
		t.Errorf("the engine link cannot listen on localhost: %v", err)
	} else {
		c, err := net.Dial("tcp", "127.0.0.1:"+testEnginePort)
		if err != nil {
			t.Errorf("the engine cannot reach the local link: %v", err)
		} else {
			_ = c.Close()
		}
		_ = ln.Close()
	}
	if ip := lanIP(); ip == "" { // a helper in the middle of a chain: the next Mac reaches it on its address
		t.Error("this Mac has no address on the network")
	} else if ln, err := net.Listen("tcp", net.JoinHostPort(ip, testEnginePort)); err != nil {
		t.Errorf("the link for the next Mac cannot listen on %s: %v", ip, err)
	} else {
		if c, err := net.Dial("tcp", ln.Addr().String()); err != nil {
			t.Errorf("the link for the next Mac cannot be reached: %v", err)
		} else {
			_ = c.Close()
		}
		_ = ln.Close()
	}
	hp, err := (dnssd{}).lookup(name)
	if err != nil {
		t.Errorf("Bonjour in the sandbox: %v", err)
	}
	h, _, _ := net.SplitHostPort(hp)
	if addrs, err := net.LookupHost(h); err == nil && len(addrs) > 0 { // the worker dials this name
		t.Logf("the name from Bonjour resolves to %d addresses", len(addrs))
	} else {
		t.Errorf("the name from Bonjour does not resolve in the sandbox: %v", err)
	}
	if c, err := net.Dial("tcp", "127.0.0.1:"+testWebPort); err != nil {
		t.Errorf("the serving Mac's port: %v", err)
	} else {
		_ = c.Close()
	}
	if c, err := net.DialTimeout("tcp", "127.0.0.1:"+testOtherPort, 2*time.Second); err == nil {
		_ = c.Close()
		t.Error("the sandbox lets the worker reach another port: the sandbox does not work")
	}
}
