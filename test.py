import sys
import time

# Required to handle the massive size of the 100,000th Fibonacci number
sys.set_int_max_str_digits(30000)
sys.setrecursionlimit(110000)

# --- YOUR ORIGINAL METHODS ---

# def fib(n: int) -> int:
#     if n <= 1: return n
#     else: return fib(n - 1) + fib(n - 2) # O(2^n) - Too slow for 100k


def fibonacci(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def fib_iter(n: int) -> int:
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b


def fib_memo(n: int, memo: dict = None) -> int:
    if memo is None:
        memo = {}
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    memo[n] = fib_memo(n - 1, memo) + fib_memo(n - 2, memo)
    return memo[n]


def fib_matrix(n: int) -> int:
    if n <= 1:
        return n
    matrix = [[1, 1], [1, 0]]
    for _ in range(2, n + 1):
        matrix = [
            [matrix[0][0] + matrix[1][0], matrix[0][1] + matrix[1][1]],
            [matrix[0][0], matrix[0][1]],
        ]
    return matrix[0][0]


# def fib_binet(n: int) -> int:
#     phi = (1 + 5 ** 0.5) / 2
#     psi = (1 - 5 ** 0.5) / 2
#     return int((phi ** n - psi ** n) / (phi - psi)) # Precision Error (Overflow)


def fib_tail(n: int, a: int = 0, b: int = 1) -> int:
    if n == 0:
        return a
    elif n == 1:
        return b
    else:
        return fib_tail(n - 1, b, a + b)


# def fib_dp(n: int) -> int:
#     if n <= 1: return n
#     dp = [0] * (n + 1) # Memory intensive: allocates 100,000 large objects
#     dp[1] = 1
#     for i in range(2, n + 1):
#         dp[i] = dp[i - 1] + dp[i - 2]
#     return dp[n]


def fib_yt(n: int) -> int:
    def fib_pair(k: int) -> tuple[int, int]:
        if k <= 1:
            return (k, 1)
        fh, fh1 = fib_pair(k >> 1)
        fk = fh * ((fh1 << 1) - fh)
        fk1 = fh1**2 + fh**2
        if k & 1:
            fk, fk1 = fk1, fk + fk1
        return fk, fk1

    return fib_pair(n)[0]


# --- BENCHMARK RUNNER ---

N = 10_000_000
methods = [
    ("fibonacci (Iterative A)", fibonacci),
    ("fib_iter (Iterative B)", fib_iter),
    ("fib_matrix (Linear Matrix)", fib_matrix),
    ("fib_memo (Memoized)", fib_memo),
    ("fib_tail (Tail Recursive)", fib_tail),
    ("fib_yt (Fast Doubling)", fib_yt),
]

print(f"Benchmarking Fibonacci calculation for N={N}...\n")
print(f"{'Method':<25} | {'Time (seconds)':<15}")
print("-" * 45)

for name, func in methods:
    start_time = time.time()
    try:
        result = func(N)
        end_time = time.time()
        print(f"{name:<25} | {end_time - start_time:.5f}s")
    except Exception as e:
        print(f"{name:<25} | Failed: {e}")
