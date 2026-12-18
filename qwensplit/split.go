package main

import "sort"

const (
	layers      = 40 // of Qwen4-35B-A3B
	keepFreePct = 30 // of the memory of each Mac stays free when the model is loaded
	protocol    = 3  // changes when an old worker cannot work with a new mini (3: chains, MLXASM-6)
)

// model is what one precision costs, in MiB.
type model struct {
	experts   int // the 256 experts of one layer
	dense     int // all else of one layer
	miniFixed int // embedding, draft model and buffers on the mini, and the output head when it is alone
	farFixed  int // output head and buffers on the other Mac
	minCache  int // the engine refuses less
}

var precisions = map[int]model{
	4: {experts: 432, dense: 20, miniFixed: 3400, farFixed: 1300, minCache: 1024},
	8: {experts: 816, dense: 92, miniFixed: 3400, farFixed: 2600, minCache: 1750},
}

// budgetMiB is what the model may use on a Mac with this much memory in total and free.
func budgetMiB(totalMiB, freePct int) int {
	return max(0, totalMiB*(freePct-keepFreePct)/100)
}

// enoughForMini and enoughForFar say whether a Mac can take part at all, with any number of layers.
func enoughForMini(m model, budget int) bool {
	return budget >= m.miniFixed+layers*m.dense+m.minCache
}

func enoughForFar(m model, budget int) bool {
	return budget >= m.farFixed+layers*m.dense+m.minCache
}

// share is one Mac's part of the agreement. For the controller, Layer is the first layer that it does
// not run, and Layer == layers means that it works alone. A helper runs layers Layer..End-1. With
// End < layers it is in the middle of a chain: it passes the state on to the next Mac (MLXASM-6).
type share struct {
	Bits         int
	Layer        int
	End          int `json:",omitempty"`
	MiniCacheMiB int `json:",omitempty"`
	FarCacheMiB  int `json:",omitempty"`
	// The engine link of a helper: the Mac before it (Up "" is the controller) and the Mac after it
	// (DownPin "" when this helper runs the last layer). Up is the address that the controller sees.
	Up      string `json:",omitempty"`
	UpPin   string `json:",omitempty"`
	DownPin string `json:",omitempty"`
}

// negotiate divides the layers between the mini and the helpers that offer far[i] MiB. The mini keeps
// as many layers as fit in its budget, because its GPU is the faster one. The helpers follow, the
// largest offer first, and only as many as the model needs, because each Mac in the chain costs time
// on each step. If all of them together are too small, each gets a part in proportion, and the disk
// covers what does not fit. It gives the share of the mini and one share for each offer, in the order
// of far; a helper with Layer == layers gets no part.
func negotiate(bits, miniMiB int, far ...int) (share, []share) {
	m := precisions[bits]
	per := m.experts + m.dense
	cache := func(budget, fixed, n int) int {
		return max(m.minCache, min(budget-fixed-n*m.dense, n*m.experts+64))
	}
	parts := make([]share, len(far))
	for i := range parts {
		parts[i] = share{Bits: bits, Layer: layers, End: layers}
	}
	var who []int // the helpers that can take part, the largest offer first
	for i, f := range far {
		if enoughForFar(m, f) {
			who = append(who, i)
		}
	}
	sort.SliceStable(who, func(a, b int) bool { return far[who[a]] > far[who[b]] })
	room := []int{max(0, (miniMiB-m.miniFixed)/per)} // whole layers that fit, on each Mac of the chain
	sum, n := room[0], 0
	for ; n < len(who) && n < layers-2 && (n == 0 || sum < layers); n++ {
		room = append(room, (far[who[n]]-m.farFixed)/per)
		sum += room[n+1]
	}
	if n == 0 {
		return share{Bits: bits, Layer: layers, MiniCacheMiB: cache(miniMiB, m.miniFixed, layers)}, parts
	}
	// b[j] is the first layer of Mac j of the chain: 0 for the mini, layers after the last helper
	b := make([]int, n+2)
	b[n+1] = layers
	for j, cum := 1, 0; j <= n; j++ {
		cum += room[j-1]
		b[j] = cum
		if sum < layers {
			b[j] = (layers*cum + sum/2) / sum
		}
	}
	for j := 1; j <= n; j++ { // the engine needs at least two layers on the mini and one on each helper
		b[j] = max(b[j], b[j-1]+1, 2)
	}
	for j := n; j >= 1; j-- {
		b[j] = min(b[j], b[j+1]-1)
	}
	for j, i := range who[:n] {
		parts[i] = share{Bits: bits, Layer: b[j+1], End: b[j+2], FarCacheMiB: cache(far[i], m.farFixed, b[j+2]-b[j+1])}
	}
	return share{Bits: bits, Layer: b[1], MiniCacheMiB: cache(miniMiB, m.miniFixed, b[1])}, parts
}
