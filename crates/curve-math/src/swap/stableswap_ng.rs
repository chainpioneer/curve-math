//! Pool-level get_amount_out for StableSwapNG (plain + meta NG pools).
//!
//! -1 offset. Fee before denormalize. Dynamic fee with avg xp.

use alloy_primitives::U256;

use crate::core::stableswap_ng::{
    dynamic_fee, get_d, get_y, A_PRECISION, FEE_DENOMINATOR, PRECISION,
};

pub fn get_amount_out(
    balances: &[U256],
    rates: &[U256],
    amp: U256,
    fee: U256,
    offpeg_fee_multiplier: U256,
    i: usize,
    j: usize,
    dx: U256,
) -> Option<U256> {
    if dx.is_zero() {
        return None;
    }

    let precision = U256::from(PRECISION);

    let xp: Vec<U256> = balances
        .iter()
        .zip(rates.iter())
        .map(|(b, r)| *b * *r / precision)
        .collect();

    let d = get_d(&xp, amp)?;
    quote(&xp, rates, d, amp, fee, offpeg_fee_multiplier, i, j, dx)
}

// The invariant is unchanged throughout an inverse search.
fn quote(
    xp: &[U256],
    rates: &[U256],
    d: U256,
    amp: U256,
    fee: U256,
    offpeg_fee_multiplier: U256,
    i: usize,
    j: usize,
    dx: U256,
) -> Option<U256> {
    let precision = PRECISION;
    let x_new = xp[i].checked_add(dx.checked_mul(rates[i])? / precision)?;
    let y_new = get_y(i, j, x_new, xp, d, amp)?;

    if xp[j] <= y_new {
        return None;
    }

    // Vyper: dy = xp[j] - y - 1
    let dy = xp[j] - y_new - U256::from(1);

    // Vyper: fee = _dynamic_fee((xp[i]+x)/2, (xp[j]+y)/2, ...) * dy / FEE_DENOM
    let fee_rate = dynamic_fee(
        (xp[i] + x_new) / U256::from(2u64),
        (xp[j] + y_new) / U256::from(2u64),
        fee,
        offpeg_fee_multiplier,
    );
    let fee_amount = fee_rate * dy / U256::from(FEE_DENOMINATOR);

    // Vyper: return (dy - fee) * PRECISION / rates[j]
    let result = (dy - fee_amount) * precision / rates[j];
    if result.is_zero() {
        return None;
    }

    Some(result)
}

/// Like `get_amount_out` but also returns the admin fee deduction (in native units).
/// On-chain: `balances[j] -= dy + dy_admin_fee`.
pub fn get_amount_out_with_admin_fee(
    balances: &[U256],
    rates: &[U256],
    amp: U256,
    fee: U256,
    offpeg_fee_multiplier: U256,
    i: usize,
    j: usize,
    dx: U256,
) -> Option<(U256, U256)> {
    if dx.is_zero() {
        return None;
    }
    let precision = U256::from(PRECISION);
    let admin_fee = U256::from(5_000_000_000u64); // 50%, constant across Curve

    let xp: Vec<U256> = balances
        .iter()
        .zip(rates.iter())
        .map(|(b, r)| *b * *r / precision)
        .collect();

    let d = get_d(&xp, amp)?;
    let x_new = xp[i] + dx * rates[i] / precision;
    let y_new = get_y(i, j, x_new, &xp, d, amp)?;

    if xp[j] <= y_new {
        return None;
    }

    let dy = xp[j] - y_new - U256::from(1);
    let fee_rate = dynamic_fee(
        (xp[i] + x_new) / U256::from(2u64),
        (xp[j] + y_new) / U256::from(2u64),
        fee,
        offpeg_fee_multiplier,
    );
    let dy_fee = fee_rate * dy / U256::from(FEE_DENOMINATOR);
    let result = (dy - dy_fee) * precision / rates[j];
    if result.is_zero() {
        return None;
    }

    let dy_admin_fee = dy_fee * admin_fee / U256::from(FEE_DENOMINATOR) * precision / rates[j];
    Some((result, dy_admin_fee))
}

/// Return an input verified against the forward swap, or None if the
/// requested output cannot be covered within the bounded search.
/// As with get_dx, this does not promise the smallest possible input.
pub fn get_amount_in(
    balances: &[U256],
    rates: &[U256],
    amp: U256,
    fee: U256,
    offpeg_fee_multiplier: U256,
    i: usize,
    j: usize,
    desired_output: U256,
) -> Option<U256> {
    if desired_output.is_zero()
        || desired_output >= *balances.get(j)?
        || i == j
        || i >= balances.len()
        || balances.len() != rates.len()
        || rates.iter().any(|r| r.is_zero())
        || fee >= FEE_DENOMINATOR
    {
        return None;
    }
    let xp: Vec<U256> = balances
        .iter()
        .zip(rates)
        .map(|(b, r)| Some(b.checked_mul(*r)? / PRECISION))
        .collect::<Option<_>>()?;
    let d = get_d(&xp, amp)?;
    let forward = |dx| quote(&xp, rates, d, amp, fee, offpeg_fee_multiplier, i, j, dx);

    // Keep already executable quotes byte-for-byte, including pools with
    // different decimal scales. Only recover a missing inverse.
    if let Some(dx) = previous_inverse(
        &xp,
        rates,
        d,
        amp,
        fee,
        offpeg_fee_multiplier,
        i,
        j,
        desired_output,
        forward,
    ) {
        return Some(dx);
    }

    let one = U256::from(1u64);
    let two = U256::from(2u64);
    // Minimum net amount in normalized units before output truncation.
    let net = desired_output.checked_mul(rates[j])?.div_ceil(PRECISION);
    let mut f = dynamic_fee(xp[i], xp[j], fee, offpeg_fee_multiplier);
    let mut dx = net.checked_mul(PRECISION)?.div_ceil(rates[i]).max(one);
    // A lower bound on fees also gives a hard ceiling on reachable output.
    let gross = |f| {
        (net - one)
            .checked_mul(FEE_DENOMINATOR)?
            .checked_div(FEE_DENOMINATOR.checked_sub(f)?)?
            .checked_add(one)
    };
    if gross(fee)? >= xp[j] {
        return None;
    }
    for _ in 0..16 {
        // raw - floor(raw * f / F) >= net iff raw > (net-1)*F/(F-f).
        // In exchange raw = xp[j] - y - 1, so invert at the exclusive y bound.
        let Some(y) = xp[j].checked_sub(gross(f)?) else {
            break;
        };
        if y.is_zero() {
            break;
        }
        let Some(x) = get_y(j, i, y, &xp, d, amp) else {
            break;
        };
        dx = x
            .saturating_sub(xp[i])
            .checked_add(one)?
            .checked_mul(PRECISION)?
            .div_ceil(rates[i]);
        let next = dynamic_fee(
            xp[i].checked_add(x)? / two,
            xp[j].checked_add(y)? / two,
            fee,
            offpeg_fee_multiplier,
        );
        if next == f {
            break;
        }
        f = next;
    }

    // Integer inversion and fee boundaries can still miss a wei. Never
    // return an input unless the executable forward calculation covers dy.
    let got = forward(dx).unwrap_or_default();
    if got >= desired_output {
        return Some(dx);
    }
    let covers = |v| forward(v).is_some_and(|got| got >= desired_output);
    let mut lo = dx;
    let short = desired_output - got;
    let mut step = short.checked_mul(rates[j])?.div_ceil(rates[i]).max(one);
    for _ in 0..32 {
        dx = lo.checked_add(step)?;
        if covers(dx) {
            while dx - lo > one {
                let mid = lo + (dx - lo) / two;
                if covers(mid) {
                    dx = mid;
                } else {
                    lo = mid;
                }
            }
            return Some(dx);
        }
        lo = dx;
        step = step.checked_mul(two)?;
    }
    None
}

fn previous_inverse(
    xp: &[U256],
    rates: &[U256],
    d: U256,
    amp: U256,
    fee: U256,
    offpeg_fee_multiplier: U256,
    i: usize,
    j: usize,
    desired_output: U256,
    forward: impl Fn(U256) -> Option<U256>,
) -> Option<U256> {
    let precision = PRECISION;
    let fee_denom = FEE_DENOMINATOR;
    let two = U256::from(2u64);
    let one = U256::from(1u64);
    // On-chain exchange() does:
    //   dy_raw = xp[j] - get_y(xp_with_dx) - 1
    //   fee_amount = dynamic_fee((xp[i]+x_new)/2, (xp[j]+y_new)/2, ...) * dy_raw / FEE_DENOM
    //   dy = (dy_raw - fee_amount) * PRECISION / rates[j]
    //
    // We want dx such that dy = desired_output.
    // Strategy: compute dy_raw from desired_output by inverting the fee,
    // then find x_new via get_y, then derive dx.
    // Two passes estimate the dynamic fee. Verify the result before returning.

    let dy_target_norm = desired_output * rates[j] / precision;

    // Pass 1: estimate fee from pre-swap xp
    let fee_est = dynamic_fee(xp[i], xp[j], fee, offpeg_fee_multiplier);
    let dy_raw_est =
        (dy_target_norm * fee_denom + fee_denom - fee_est - one) / (fee_denom - fee_est) + one; // +1 for the -1 offset in dy_raw = xp[j] - y - 1

    if xp[j] <= dy_raw_est {
        return None;
    }
    let y_new_est = xp[j] - dy_raw_est;
    let x_new_est = get_y(j, i, y_new_est, xp, d, amp)?;

    // Pass 2: recompute with actual dynamic fee from avg xp
    let fee_actual = dynamic_fee(
        (xp[i] + x_new_est) / two,
        (xp[j] + y_new_est) / two,
        fee,
        offpeg_fee_multiplier,
    );
    let dy_raw = (dy_target_norm * fee_denom + fee_denom - fee_actual - one)
        / (fee_denom - fee_actual)
        + one;

    if xp[j] <= dy_raw {
        return None;
    }
    let y_new = xp[j] - dy_raw;
    let x_new = get_y(j, i, y_new, xp, d, amp)?;

    if x_new <= xp[i] {
        return None;
    }

    // dx in native units, round up to guarantee overshoot
    let dx = ((x_new - xp[i]).checked_mul(precision)? / rates[i]).checked_add(one)?;

    // Keep the historical correction sequence to avoid changing successful
    // buy orders. When it stalls, solve for the fee in normalized units.
    let mut dx = dx;
    for _ in 0..8 {
        let got = forward(dx).unwrap_or_default();
        if got >= desired_output {
            return Some(dx);
        }
        let deficit_norm = (desired_output - got).checked_mul(rates[i])? / precision;
        let bump = deficit_norm.checked_mul(precision)? / rates[i] + one;
        dx = dx.checked_add(bump)?;
    }
    None
}

/// Spot price dy/dx including fee, returned as (numerator, denominator).
/// Analytical: from implicit differentiation of StableSwap invariant.
/// Uses dynamic fee at current pool state (zero trade size).
pub fn spot_price(
    balances: &[U256],
    rates: &[U256],
    amp: U256,
    fee: U256,
    offpeg_fee_multiplier: U256,
    i: usize,
    j: usize,
) -> Option<(U256, U256)> {
    let precision = U256::from(PRECISION);
    let fee_denom = U256::from(FEE_DENOMINATOR);
    let n = U256::from(balances.len());
    let ann_eff = amp.checked_mul(n)? / U256::from(A_PRECISION);
    let xp: Vec<U256> = balances
        .iter()
        .zip(rates.iter())
        .map(|(b, r)| *b * *r / precision)
        .collect();
    let d = get_d(&xp, amp)?;
    // D_P = D^(N+1) / (N^N * prod(xp)), computed iteratively
    let mut d_p = d;
    for x_k in &xp {
        d_p = d_p.checked_mul(d)?.checked_div(x_k.checked_mul(n)?)?;
    }
    // Implicit differentiation of StableSwap invariant at constant D:
    // dy/dx = (A_n + D_P/xp[i]) / (A_n + D_P/xp[j])
    // As integer fraction: (A_n*xp[i] + D_P) * bal[j] / ((A_n*xp[j] + D_P) * bal[i])
    let num_xp = ann_eff.checked_mul(xp[i])?.checked_add(d_p)?;
    let den_xp = ann_eff.checked_mul(xp[j])?.checked_add(d_p)?;
    if den_xp.is_zero() {
        return None;
    }
    let effective_fee = dynamic_fee(xp[i], xp[j], fee, offpeg_fee_multiplier);
    let numerator = num_xp
        .checked_mul(balances[j])?
        .checked_mul(fee_denom - effective_fee)?;
    let denominator = den_xp.checked_mul(balances[i])?.checked_mul(fee_denom)?;
    Some((numerator, denominator))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::stableswap_ng::A_PRECISION;

    const RATE_18: u128 = 1_000_000_000_000_000_000;

    #[test]
    fn inverse_at_execution_rate_and_legacy_rounding() {
        // Ethereum block 26650278. The historical adjustment stalls for
        // USDS/stUSDS. For LUSD/BOLD reducing the old input by 1 wei fails.
        for (balances, rates, amp, fee, m, i, want, expected) in [
            (
                [833190434444873951344158u128, 469651770414854354951841u128],
                [RATE_18, 1112860068826948831],
                50000u64,
                10000000u64,
                50000000000u64,
                0,
                89628421437925535364604u128,
                100000000000000000000000u128,
            ),
            (
                [179266071743416173560297, 388014600990426369231036],
                [RATE_18; 2],
                10000,
                4000000,
                20000000000,
                1,
                12907157165525964496341,
                13052026628526898340397,
            ),
        ] {
            let b = balances.map(U256::from);
            let r = rates.map(U256::from);
            let (a, f, m) = (U256::from(amp), U256::from(fee), U256::from(m));
            let dy = U256::from(want);
            let dx = get_amount_in(&b, &r, a, f, m, i, 1 - i, dy).unwrap();
            assert_eq!(dx, U256::from(expected));
            assert_eq!(get_amount_out(&b, &r, a, f, m, i, 1 - i, dx), Some(dy));
            assert!(get_amount_out(&b, &r, a, f, m, i, 1 - i, dx - U256::from(1)).unwrap() < dy);
            assert!(get_amount_in(&b, &r, a, f, m, i, 1 - i, b[1 - i]).is_none());
        }
    }

    #[test]
    fn different_decimals_and_three_coins_cover_the_requested_output() {
        for (b, r, a, f, m) in [
            (
                vec![675220505174248026596u128, 84341042],
                vec![RATE_18, 10u128.pow(30)],
                10000u64,
                1000000u64,
                100000000000u64,
            ),
            (
                vec![1539674405, 1735694757, 1350410110],
                vec![10u128.pow(28); 3],
                10000,
                4000000,
                125000000000,
            ),
        ] {
            let b: Vec<_> = b.into_iter().map(U256::from).collect();
            let r: Vec<_> = r.into_iter().map(U256::from).collect();
            let (a, f, m) = (U256::from(a), U256::from(f), U256::from(m));
            for i in 0..b.len() {
                for j in 0..b.len() {
                    if i == j {
                        continue;
                    }
                    for dy in [
                        U256::from(1),
                        b[j] / U256::from(100),
                        b[j] * U256::from(9) / U256::from(10),
                    ] {
                        let dx = get_amount_in(&b, &r, a, f, m, i, j, dy).unwrap();
                        assert!(get_amount_out(&b, &r, a, f, m, i, j, dx).unwrap() >= dy);
                    }
                }
            }
        }
    }

    #[test]
    fn basic_swap() {
        let b = U256::from(1_000_000_000_000_000_000_000_000u128);
        let out = get_amount_out(
            &[b, b],
            &[U256::from(RATE_18), U256::from(RATE_18)],
            U256::from(400u64) * A_PRECISION,
            U256::from(4_000_000u64),
            U256::from(20_000_000_000u64),
            0,
            1,
            U256::from(1_000_000_000_000_000_000_000u128),
        )
        .expect("swap");
        assert!(out > U256::ZERO);
    }

    #[test]
    fn roundtrip() {
        let b = U256::from(1_000_000_000_000_000_000_000_000u128);
        let balances = [b, b];
        let rates = [U256::from(RATE_18), U256::from(RATE_18)];
        let amp = U256::from(400u64) * A_PRECISION;
        let fee = U256::from(4_000_000u64);
        let offpeg = U256::from(20_000_000_000u64);
        let dx = U256::from(1_000_000_000_000_000_000_000u128);
        let dy = get_amount_out(&balances, &rates, amp, fee, offpeg, 0, 1, dx).expect("out");
        let dx_recovered =
            get_amount_in(&balances, &rates, amp, fee, offpeg, 0, 1, dy).expect("in");
        assert!(dx_recovered >= dx);
        assert!(dx_recovered <= dx + U256::from(2));
        let dy_check =
            get_amount_out(&balances, &rates, amp, fee, offpeg, 0, 1, dx_recovered).expect("check");
        assert!(dy_check >= dy);
    }

    #[test]
    fn spot_price_balanced_near_one() {
        let b = U256::from(1_000_000_000_000_000_000_000_000u128);
        let balances = [b, b];
        let rates = [U256::from(RATE_18), U256::from(RATE_18)];
        let amp = U256::from(400u64) * A_PRECISION;
        let fee = U256::from(4_000_000u64);
        let offpeg = U256::from(20_000_000_000u64);
        let (num, den) = spot_price(&balances, &rates, amp, fee, offpeg, 0, 1).expect("price");
        let diff = if num > den { num - den } else { den - num };
        assert!(diff * U256::from(1000) < den, "spot price not near 1");
    }

    #[test]
    fn spot_price_symmetry() {
        let b = U256::from(1_000_000_000_000_000_000_000_000u128);
        let balances = [b, b];
        let rates = [U256::from(RATE_18), U256::from(RATE_18)];
        let amp = U256::from(400u64) * A_PRECISION;
        let fee = U256::from(4_000_000u64);
        let offpeg = U256::from(20_000_000_000u64);
        let (num_ij, den_ij) =
            spot_price(&balances, &rates, amp, fee, offpeg, 0, 1).expect("price_ij");
        let (num_ji, den_ji) =
            spot_price(&balances, &rates, amp, fee, offpeg, 1, 0).expect("price_ji");
        let product_num = num_ij * num_ji;
        let product_den = den_ij * den_ji;
        let diff = if product_num > product_den {
            product_num - product_den
        } else {
            product_den - product_num
        };
        assert!(diff * U256::from(1000) < product_den, "symmetry violated");
    }

    #[test]
    fn spot_price_consistent_with_swap() {
        let b = U256::from(1_000_000_000_000_000_000_000_000u128);
        let balances = [b, b];
        let rates = [U256::from(RATE_18), U256::from(RATE_18)];
        let amp = U256::from(400u64) * A_PRECISION;
        let fee = U256::from(4_000_000u64);
        let offpeg = U256::from(20_000_000_000u64);
        let dx = U256::from(1_000_000_000_000_000u128);
        let dy = get_amount_out(&balances, &rates, amp, fee, offpeg, 0, 1, dx).expect("out");
        let (num, den) = spot_price(&balances, &rates, amp, fee, offpeg, 0, 1).expect("price");
        let lhs = dy * den;
        let rhs = dx * num;
        let diff = if lhs > rhs { lhs - rhs } else { rhs - lhs };
        assert!(
            diff * U256::from(100) < rhs,
            "spot price inconsistent with swap"
        );
    }
}
