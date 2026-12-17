package main

const (
	layers      = 40 // of Qwen4-35B-A3B
	keepFreePct = 30 // of the memory of each Mac stays free when the model is loaded
	protocol    = 2  // changes when an old worker cannot work with a new mini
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

// share is the agreement between the two Macs. The far Mac runs layers Layer..39.
// Layer == layers means that the mini works alone.
type share struct {
	Bits         int
	Layer        int
	MiniCacheMiB int
	FarCacheMiB  int
}

// negotiate gives the mini as many layers as fit in its budget, because its GPU is the faster
// one, and the other Mac the rest. If both together are too small, each gets a part in
// proportion, and the disk covers what does not fit. The mini must have enough.
func negotiate(bits, miniMiB, farMiB int) share {
	m := precisions[bits]
	k := layers
	if enoughForFar(m, farMiB) {
		mini := max(0, (miniMiB-m.miniFixed)/(m.experts+m.dense))
		far := (farMiB - m.farFixed) / (m.experts + m.dense)
		if mini+far >= layers {
			k = max(mini, layers-far)
		} else {
			k = (layers*mini + (mini+far)/2) / (mini + far)
		}
		k = min(max(k, 2), layers-1) // the engine needs at least two layers here and one there
	}
	cache := func(budget, fixed, n int) int {
		return max(m.minCache, min(budget-fixed-n*m.dense, n*m.experts+64))
	}
	s := share{Bits: bits, Layer: k, MiniCacheMiB: cache(miniMiB, m.miniFixed, k)}
	if k < layers {
		s.FarCacheMiB = cache(farMiB, m.farFixed, layers-k)
	}
	return s
}
