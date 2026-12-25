use bitllm_cognitive_model::tasks::{CopyTask, SyntheticTask};
use bitllm_cognitive_model::{CognitiveCell, TokenDecoder, TokenEncoder};
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use rand::{Rng, SeedableRng};

const DIMS: usize = 4096;
const SEED: u64 = 42;

fn bench_encode_one_token(c: &mut Criterion) {
    let encoder = TokenEncoder::new(1024, DIMS, SEED);
    let mut cell = CognitiveCell::new(DIMS, SEED);
    let mut state = bitllm_cognitive_model::CognitiveState::new(DIMS);
    let input = encoder.encode(123).clone();

    let mut group = c.benchmark_group("encode_one_token");
    group.throughput(Throughput::Elements(1));
    group.bench_function("dims_4096", |b| {
        b.iter(|| {
            cell.apply(
                bitllm_cognitive_model::Operation::Encode,
                black_box(&input),
                black_box(&mut state),
                0,
            );
        });
    });
    group.finish();
}

fn bench_recall_one(c: &mut Criterion) {
    let encoder = TokenEncoder::new(1024, DIMS, SEED);
    let mut cell = CognitiveCell::new(DIMS, SEED);
    // Pre-populate memory with 1,000 random associations.
    let mut rng = rand::rngs::StdRng::seed_from_u64(SEED);
    for _ in 0..1000 {
        let k = rng.gen_range(0..512);
        let v = rng.gen_range(512..1024);
        cell.memory
            .store(encoder.encode(k).clone(), encoder.encode(v).clone());
    }
    let query = encoder.encode(7).clone();
    let mut state = bitllm_cognitive_model::CognitiveState::new(DIMS);

    let mut group = c.benchmark_group("recall_one");
    group.throughput(Throughput::Elements(1));
    group.bench_function("memory_1k", |b| {
        b.iter(|| {
            cell.apply(
                bitllm_cognitive_model::Operation::Recall,
                black_box(&query),
                black_box(&mut state),
                0,
            );
        });
    });
    group.finish();
}

fn bench_copy_sequence(c: &mut Criterion) {
    let encoder = TokenEncoder::new(1024, DIMS, SEED);
    let decoder = TokenDecoder::new(encoder.clone());
    let mut rng = rand::rngs::StdRng::seed_from_u64(SEED);
    let mut group = c.benchmark_group("copy_sequence");
    for len in [16, 64, 256, 1024] {
        let task = CopyTask::new(1024, len);
        group.throughput(Throughput::Elements(len as u64));
        group.bench_function(format!("len_{len}"), |b| {
            b.iter(|| {
                let mut cell = CognitiveCell::new(DIMS, SEED);
                let (input, _) = task.sample(&mut rng);
                let _ = black_box(task.evaluate(&mut cell, &encoder, &decoder, &input));
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_encode_one_token,
    bench_recall_one,
    bench_copy_sequence
);
criterion_main!(benches);
