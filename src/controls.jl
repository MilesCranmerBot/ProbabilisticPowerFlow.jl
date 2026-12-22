# The normal map of the box [lo, hi] for one control device. Inside the box the device
# value u is s and the voltage v is held at vset. Outside it u stays at the limit and the
# excess of s moves the voltage, v = vset - σ scale (s - u). σ is 1 when a larger u raises
# the voltage and -1 when it lowers it. Returns u, v and their derivatives in s. At a kink
# it takes the inside slope, which is the PV bus.
function box_map(lo, hi, vset, scale, σ, s)
    if s > hi
        return hi, 0.0, vset - σ * scale * (s - hi), -σ * scale
    elseif s < lo
        return lo, 0.0, vset - σ * scale * (s - lo), -σ * scale
    end
    return s, 1.0, vset, 0.0
end

# box_map maps s to voltage v.
# At the setpoint every s in [lo, hi] gives v, so it
# returns the device value u.
function box_slot(lo, hi, vset, scale, σ, v, u)
    d = (vset - v) / (σ * scale)
    if d > 0
        return hi + d
    elseif d < 0
        return lo + d
    end
    return u
end
