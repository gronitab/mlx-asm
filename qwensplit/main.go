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
	"strings"
)

var itoa = strconv.Itoa

// token returns the shared key, and makes it the first time.
func token(dir string) (string, error) {
	name := filepath.Join(dir, "key")
	if b, err := os.ReadFile(name); err == nil {
		return strings.TrimSpace(string(b)), nil
	}
	b := make([]byte, 16)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	t := hex.EncodeToString(b)
	return t, os.WriteFile(name, []byte(t+"\n"), 0o600)
}

func main() {
	if len(os.Args) == 2 && os.Args[1] == "worker" {
		host := os.Getenv("QWEN_MINI") // address:port
		id := make([]byte, 8)
		if _, err := rand.Read(id); err != nil {
			log.Fatal(err)
		}
		w := &worker{base: "http://" + host, host: strings.Split(host, ":")[0], token: os.Getenv("QWEN_KEY"), id: hex.EncodeToString(id), log: &tail{}}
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
	if _, ok := precisions[m.bits]; m.lan == "" || !ok {
		fmt.Fprintln(os.Stderr, "usage: qwensplit -lan <address> [-bits 4|8] | qwensplit worker")
		os.Exit(2)
	}
	if err := os.MkdirAll(m.state, 0o700); err != nil {
		log.Fatal(err)
	}
	var err error
	if m.token, err = token(m.state); err != nil {
		log.Fatal(err)
	}
	log.Fatal(m.run())
}
