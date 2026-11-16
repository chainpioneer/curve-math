#![cfg(feature = "swap")]
use curve_math::exchange::TwoCryptoV1State;

// Base auction 29999356: the first pool panicked for coin 1 -> 0, dx=60.
fn state(index: usize) -> TwoCryptoV1State {
    match index {
        0 => TwoCryptoV1State {
            balances: ["281016324622960214898591".parse().unwrap(), "56726913385260002076618".parse().unwrap()],
            price_scale: "4503592042522659296".parse().unwrap(),
            price_oracle: "4913494187410903558".parse().unwrap(),
            last_prices: "4871698256932475428".parse().unwrap(),
            last_prices_timestamp: 1794827272,
            d: "536087815179794574956814".parse().unwrap(),
            virtual_price: "1082971605642670450".parse().unwrap(),
            xcp_profit: "1165874524221187813".parse().unwrap(),
            xcp_profit_a: "1165874524221187813".parse().unwrap(),
            admin_fee: "5000000000".parse().unwrap(),
            ann: "400000".parse().unwrap(),
            gamma: "145000000000000".parse().unwrap(),
            mid_fee: "26000000".parse().unwrap(),
            out_fee: "45000000".parse().unwrap(),
            fee_gamma: "230000000000000".parse().unwrap(),
            precisions: ["1".parse().unwrap(), "1".parse().unwrap()],
            total_supply: "116629751138895637551703".parse().unwrap(),
            allowed_extra_profit: "2000000000000".parse().unwrap(),
            adjustment_step: "146000000000000".parse().unwrap(),
            ma_half_time: "600".parse().unwrap(),
            not_adjusted: false,
            future_a_gamma_time: "0".parse().unwrap(),
            eth_variant: true,
        },
        1 => TwoCryptoV1State {
            balances: ["238780969990211599100".parse().unwrap(), "190316825554450654721".parse().unwrap()],
            price_scale: "1143527299870572074".parse().unwrap(),
            price_oracle: "1143626819036203215".parse().unwrap(),
            last_prices: "1144091729558657124".parse().unwrap(),
            last_prices_timestamp: 1794817279,
            d: "456412732572344897961".parse().unwrap(),
            virtual_price: "1017407290665584740".parse().unwrap(),
            xcp_profit: "1025269425011336250".parse().unwrap(),
            xcp_profit_a: "1025265251822597866".parse().unwrap(),
            admin_fee: "5000000000".parse().unwrap(),
            ann: "20000000".parse().unwrap(),
            gamma: "10000000000000000".parse().unwrap(),
            mid_fee: "3000000".parse().unwrap(),
            out_fee: "45000000".parse().unwrap(),
            fee_gamma: "300000000000000000".parse().unwrap(),
            precisions: ["1".parse().unwrap(), "1".parse().unwrap()],
            total_supply: "209753705495611269557".parse().unwrap(),
            allowed_extra_profit: "10000000000".parse().unwrap(),
            adjustment_step: "5500000000000".parse().unwrap(),
            ma_half_time: "600".parse().unwrap(),
            not_adjusted: false,
            future_a_gamma_time: "0".parse().unwrap(),
            eth_variant: true,
        },
        _ => unreachable!(),
    }
}

#[test]
fn dust_swaps_return_none_instead_of_wrapping_or_panicking() {
    for pool in 0..2 {
        for i in 0..2 {
            for dx in [1u64, 60] {
                for timestamp in [0, 1794829560] {
                    let mut s = state(pool);
                    assert!(s.exchange(i, 1-i, dx.to_string().parse().unwrap(), timestamp).is_none());
                }
            }
        }
    }
}

#[test]
fn normal_swaps_keep_their_original_outputs() {
    let expected = [
        ["204064443679084516", "4858007497204111649"],
        ["874014338416546936", "1143345898862118541"],
    ];
    for pool in 0..2 {
        for i in 0..2 {
            for timestamp in [0, 1794829560] {
                let mut s = state(pool);
                let result = s.exchange(i, 1-i, "1000000000000000000".parse().unwrap(), timestamp).unwrap();
                assert_eq!(result.dy.to_string(), expected[pool][i]);
                let balance = s.balances[1-i];
                if let Some(next) = s.exchange(i, 1-i, "60".parse().unwrap(), timestamp) {
                    assert!(next.dy < balance);
                }
            }
        }
    }
}
