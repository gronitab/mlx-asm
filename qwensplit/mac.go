package main

import (
	"encoding/binary"
	"syscall"
)

// mac is what one Mac tells the other about itself.
type mac struct {
	Chip, MacOS       string
	TotalMiB, FreePct int
}

func thisMac() mac {
	chip, _ := syscall.Sysctl("machdep.cpu.brand_string")
	os, _ := syscall.Sysctl("kern.osproductversion")
	mem, _ := sysctl64("hw.memsize")
	return mac{Chip: chip, MacOS: os, TotalMiB: int(mem >> 20), FreePct: freePct()}
}

// sysctl64 pads the value, because syscall.Sysctl drops a trailing zero byte.
func sysctl64(name string) (uint64, error) {
	s, err := syscall.Sysctl(name)
	b := make([]byte, 64)
	copy(b, s)
	return binary.LittleEndian.Uint64(b), err
}

// freePct is the number that memory_pressure prints. -1 means that it cannot be read.
func freePct() int {
	v, err := syscall.SysctlUint32("kern.memorystatus_level")
	if err != nil {
		return -1
	}
	return int(v)
}

func swapMiB() int {
	s, err := syscall.Sysctl("vm.swapusage")
	if err != nil {
		return 0
	}
	b := make([]byte, 64)
	copy(b, s)
	return int(binary.LittleEndian.Uint64(b[16:]) >> 20) // total, available, used
}

// tight says why this Mac needs its memory back, or "".
func tight(free, swapGrowth int) string {
	switch {
	case free < 0:
		return "the free memory cannot be read"
	case free < 13:
		return "free memory is low"
	case swapGrowth > 1200:
		return "the Mac started to swap"
	}
	return ""
}
