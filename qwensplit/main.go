// qwensplit runs Qwen 4 on the mini and, when a second Mac offers spare memory, gives that Mac
// the last layers. See docs/two-macs.md.
package main

import (
	"crypto/rand"
	"encoding/hex"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"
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
		id, err := loadIdentity("state")
		if err != nil {
			log.Fatal(err)
		}
		w := newWorker(os.Getenv("QWEN_MINI"), os.Getenv("QWEN_PIN"), id, dnssd{})
		w.run1 = hex.EncodeToString(run)
		log.Fatal(w.run())
	}
	home, _ := os.UserHomeDir()
	data := flag.String("data", filepath.Join(home, "QwenSplit"), "the folder for the model, the programs and the key")
	m := &mini{}
	flag.StringVar(&m.lan, "lan", "", "this Mac's address on the home network")
	flag.StringVar(&m.src, "engine", "", "the mlx-asm folder, built (default: <data>/mlx-asm)")
	flag.StringVar(&m.dist, "dist", "", "the programs for the other Mac (default: <data>/dist)")
	flag.StringVar(&m.models, "models", "", "the 8-bit model files (default: <data>/models)")
	flag.StringVar(&m.q4, "q4", "", "the 4-bit model file (default: <data>/q4a.bin)")
	flag.StringVar(&m.state, "state", "", "the key and the plans (default: <data>/state)")
	flag.IntVar(&m.maxMiB, "max-mib", 0, "use at most this much memory on this Mac")
	flag.IntVar(&m.bits, "bits", 4, "4 or 8")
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
	if a := flag.Args(); len(a) == 2 && a[0] == "approve" {
		who, err := m.book.approve(a[1])
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("paired: %s\n", who)
		return
	}
	if _, ok := precisions[m.bits]; m.lan == "" || !ok || flag.NArg() > 0 {
		fmt.Fprintln(os.Stderr, "usage: qwensplit -lan <address> [-bits 4|8] | qwensplit [-state <folder>] approve <code> | qwensplit worker")
		os.Exit(2)
	}
	if err := os.MkdirAll(m.state, 0o700); err != nil {
		log.Fatal(err)
	}
	var err error
	if m.id, err = loadIdentity(m.state); err != nil {
		log.Fatal(err)
	}
	if m.engineAt, err = freeLoopback(); err != nil {
		log.Fatal(err)
	}
	m.find = dnssd{}
	log.Fatal(m.run())
}
