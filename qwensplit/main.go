// qwensplit runs Qwen 4 on the mini and, when a second Mac offers spare memory, gives that Mac
// the last layers. See docs/two-macs.md.
package main

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"sync"
	"syscall"
)

var itoa = strconv.Itoa

func main() {
	if len(os.Args) == 2 && os.Args[1] == "worker" {
		run := make([]byte, 8)
		if _, err := rand.Read(run); err != nil {
			log.Fatal(err)
		}
		if err := os.MkdirAll("state", 0o700); err != nil {
			log.Fatal(err)
		}
		lock, err := holdRunLock("state")
		if err != nil {
			log.Fatal(err)
		}
		defer func() { _ = lock.Close() }()
		id, err := loadIdentity("state")
		if err != nil {
			log.Fatal(err)
		}
		stopOnSignal()
		w := newWorker(os.Getenv("QWEN_MINI"), os.Getenv("QWEN_PIN"), id, dnssd{})
		w.run1, w.state = hex.EncodeToString(run), "state"
		log.Fatal(w.run())
	}
	home, _ := os.UserHomeDir()
	data := flag.String("data", filepath.Join(home, "QwenSplit"), "the folder for the model, the programs and the key")
	shareDir := flag.String("share", filepath.Join(home, "QwenShare"), "the folder of the launcher, when this Mac helps another one")
	m := &mini{}
	flag.StringVar(&m.lan, "lan", "", "this Mac's address on the home network (default: the first private IPv4 address)")
	flag.StringVar(&m.src, "engine", "", "the mlx-asm folder, built (default: <data>/mlx-asm)")
	flag.StringVar(&m.dist, "dist", "", "the programs for the other Mac (default: <data>/dist)")
	flag.StringVar(&m.models, "models", "", "the 8-bit model files (default: <data>/models)")
	flag.StringVar(&m.q4, "q4", "", "the 4-bit model file (default: <data>/q4a.bin)")
	flag.StringVar(&m.state, "state", "", "the key and the plans (default: <data>/state)")
	flag.IntVar(&m.maxMiB, "max-mib", 0, "use at most this much memory on this Mac")
	flag.IntVar(&m.bits, "bits", 0, "4 or 8 (default: 4 when the 4-bit experts are there)")
	flag.Parse()
	for _, d := range []struct {
		p    *string
		name string
	}{{&m.src, "mlx-asm"}, {&m.dist, "dist"}, {&m.models, "models"}, {&m.q4, "q4a.bin"}, {&m.state, "state"}} {
		if *d.p == "" {
			*d.p = filepath.Join(*data, d.name)
		}
		if abs, err := filepath.Abs(*d.p); err == nil { // the engine runs in its own folder
			*d.p = abs
		}
	}
	m.book = &peers{dir: m.state}
	if flag.NArg() > 0 {
		os.Exit(command(*data, m.state, *shareDir, m.book, flag.Args()))
	}
	if m.lan == "" {
		addrs, _ := net.InterfaceAddrs()
		m.lan = pickLAN(addrs)
	}
	if m.bits == 0 {
		m.bits = 8
		if _, err := os.Stat(m.q4); err == nil {
			m.bits = 4
		}
	}
	if _, ok := precisions[m.bits]; m.lan == "" || !ok {
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
	if err := os.MkdirAll(m.state, 0o700); err != nil {
		log.Fatal(err)
	}
	lock, err := holdRunLock(m.state)
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = lock.Close() }()
	if m.id, err = loadIdentity(m.state); err != nil {
		log.Fatal(err)
	}
	stopOnSignal()
	if m.engineAt, err = freeLoopback(); err != nil {
		log.Fatal(err)
	}
	m.find = dnssd{}
	log.Fatal(m.run())
}

const usage = `usage:
  qwensplit [-lan <address>] [-bits 4|8] [-max-mib <MiB>]   serve the model on this Mac
  qwensplit worker                                          lend memory (the launcher starts this)
  qwensplit status                                          print the state of this Mac as JSON
  qwensplit approve <code>                                  pair the Mac that shows this code
  qwensplit forget <pin>                                    unpair a Mac
  qwensplit remove <model>                                  delete a model that no engine has loaded
  qwensplit connect '<the command from the controller>'     keep the launcher in the -share folder`

// command runs one of the commands that the app (or the owner) gives, and returns the exit code.
func command(data, state, share string, book *peers, a []string) int {
	var err error
	switch {
	case len(a) == 1 && a[0] == "status":
		b, _ := json.MarshalIndent(readStatus(data, state, share), "", "  ")
		fmt.Println(string(b))
	case len(a) == 2 && a[0] == "approve":
		var who string
		if who, err = book.approve(a[1]); err == nil {
			fmt.Printf("paired: %s\n", who)
		}
	case len(a) == 2 && a[0] == "forget":
		err = book.forget(a[1])
	case len(a) == 2 && a[0] == "remove":
		var m modelOnDisk
		if m, err = removeModel(data, state, share, a[1]); err == nil {
			fmt.Printf("removed %s: %.1f GB\n", m.Name, float64(m.Bytes)/1e9)
		}
	case len(a) == 2 && a[0] == "connect":
		var name string
		if name, err = connect(share, a[1]); err == nil {
			fmt.Printf("this Mac can now lend memory to %s\n", name)
		}
	default:
		fmt.Fprintln(os.Stderr, usage)
		return 2
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}

// stopOnSignal ends the engines before this program ends, so that the app can stop it with SIGTERM.
func stopOnSignal() {
	c := make(chan os.Signal, 1)
	signal.Notify(c, syscall.SIGTERM, syscall.SIGINT, syscall.SIGHUP)
	go func() {
		s := <-c
		log.Printf("%v: stopping", s)
		engines.stop()
		stopMu.Lock()
		for _, f := range stops {
			f()
		}
		os.Exit(0)
	}()
}

var (
	stopMu sync.Mutex
	stops  []func()
)

// atStop runs f when a stop signal ends this program.
func atStop(f func()) {
	stopMu.Lock()
	defer stopMu.Unlock()
	stops = append(stops, f)
}

// pickLAN is the address that other Macs reach this one at: a private IPv4 address first.
func pickLAN(addrs []net.Addr) string {
	var other string
	for _, a := range addrs {
		n, ok := a.(*net.IPNet)
		if !ok || n.IP.To4() == nil || n.IP.IsLoopback() || n.IP.IsLinkLocalUnicast() {
			continue
		}
		if n.IP.IsPrivate() {
			return n.IP.String()
		}
		if other == "" {
			other = n.IP.String()
		}
	}
	return other
}
