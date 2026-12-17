package main

// mac is what one Mac tells the other about itself. mac_darwin.go reads it.
type mac struct {
	Chip, MacOS       string
	TotalMiB, FreePct int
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
