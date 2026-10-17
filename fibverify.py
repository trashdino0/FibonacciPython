import os
import time

import gmpy2


def verify_fib_file_comprehensive(file_path, n):
    print(f"=== Starting Verification for F_{n} ===")

    # 1. Compute the true Fibonacci number using GMP
    print(f"\n1. Computing F_{n} natively using GMP...")
    start_time = time.time()
    true_fib = gmpy2.fib(n)
    gmp_time = time.time() - start_time
    print(f"   Done in {gmp_time:.4f} seconds!")

    # 2. Extract expected metadata dynamically from the true GMP number
    print("2. Generating expected validation constants...")
    start_time = time.time()
    true_fib_str = str(true_fib)
    expected_digits = len(true_fib_str)
    expected_first_20 = true_fib_str[:20]
    expected_last_20 = true_fib_str[-20:]
    metadata_time = time.time() - start_time
    print(f"   Done in {metadata_time:.4f} seconds!")

    # Dynamically compute the expected modulo checksum
    MOD = 10**9 + 7
    expected_mod = int(true_fib % MOD)

    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return

    # 3. Read and clean data from the file
    print(f"\n3. Reading and cleaning data from '{file_path}'...")
    start_time = time.time()

    with open(file_path, "r") as f:
        file_content = f.read()

    # Strip out formatting (newlines, spaces, etc.)
    clean_digit_string = "".join(char for char in file_content if char.isdigit())

    read_time = time.time() - start_time
    print(f"   Done in {read_time:.4f} seconds!")

    # 4. Run your original metrics/checks
    actual_digits = len(clean_digit_string)
    actual_first_20 = clean_digit_string[:20]
    actual_last_20 = clean_digit_string[-20:]

    # Calculate actual checksum from the file string
    actual_mod = 0
    for char in clean_digit_string:
        actual_mod = (actual_mod * 10 + int(char)) % MOD

    # 5. Display the original style report
    print("\n" + "-" * 50)
    print(f"Digit Count: {actual_digits} (Expected: {expected_digits})")
    print(f"First 20:    {actual_first_20} (Expected: {expected_first_20})")
    print(f"Last 20:     {actual_last_20} (Expected: {expected_last_20})")
    print(f"Checksum:    {actual_mod} (Expected: {expected_mod})")
    print("-" * 50)

    # 6. Run the final GMP absolute comparison
    print("\n4. Performing final full-value GMP comparison...")
    start_time = time.time()
    candidate_fib = gmpy2.mpz(clean_digit_string)
    gmp_match = true_fib == candidate_fib
    compare_time = time.time() - start_time
    print(f"   Done in {compare_time:.4f} seconds!")
    print("-" * 50)

    # Final evaluation logic (Original checks + GMP check)
    original_checks_passed = (
        actual_digits == expected_digits
        and actual_mod == expected_mod
        and actual_first_20 == expected_first_20
        and actual_last_20 == expected_last_20
    )

    if original_checks_passed and gmp_match:
        print(f"\nVERIFICATION SUCCESSFUL: The file matches F_{n} exactly!")
    elif original_checks_passed and not gmp_match:
        print(
            "\nVERIFICATION FAILED: Fast checks passed (hash collision!), but the full numbers DO NOT match."
        )
    else:
        print("\nVERIFICATION FAILED: The file metrics or values do not match.")


# --- User Input Section ---
if __name__ == "__main__":
    # Ask the user for the file name
    filename = input("Enter the path to the text file (e.g., fib.txt): ").strip()

    # Ask the user for the Fibonacci index number
    try:
        fib_index = int(input("Enter the Fibonacci index to verify (e.g., 50000000): "))
        verify_fib_file_comprehensive(filename, fib_index)
    except ValueError:
        print("Invalid input. Please enter a valid integer for the Fibonacci index.")
