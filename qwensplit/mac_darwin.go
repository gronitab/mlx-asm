package main

import (
	"encoding/binary"
	"syscall"
)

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
