
#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn synthetic_conv_timing() {
    use std::{hint::black_box, time::Instant};
    use crate::{conv::Conv2d,tensor::Tensor};
    for (ic, oc, h, w, k, stride) in [(32,32,20,100,3,1),(64,64,10,50,3,1),(64,128,10,50,3,2),(64,128,10,50,1,2)] {
        let weights = (0..ic * oc * k * k).map(|i| (i as i8).wrapping_mul(37)).collect();
        let conv = Conv2d::quantized(oc, ic, k, stride, weights, vec![0.003; oc], vec![0.01; oc]).with_input_quant(0.04, -7);
        let mut x = Tensor::zeros(1,ic,h,w);
        for (i, v) in x.data.iter_mut().enumerate() { *v = (i as i8).wrapping_mul(13) as f32 * 0.04; }
        let mut y = conv.forward(&x);
        let mut samples = Vec::new();
        for _ in 0..11 {
            let start = Instant::now();
            conv.forward_into(black_box(&x),black_box(&mut y),false);
            samples.push(start.elapsed().as_micros());
        }
        samples.sort();
        eprintln!("timing {ic}->{oc} {h}x{w} k{k}s{stride} median {} us sample {}", samples[5],black_box(y.data[17]));
    }
}
