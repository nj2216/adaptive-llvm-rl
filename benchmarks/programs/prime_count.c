#include <stdio.h>

static int is_prime(int value) {
  if (value < 2) {
    return 0;
  }
  for (int divisor = 2; divisor * divisor <= value; ++divisor) {
    if (value % divisor == 0) {
      return 0;
    }
  }
  return 1;
}

int main(void) {
  int count = 0;
  for (int value = 0; value < 20000; ++value) {
    count += is_prime(value);
  }
  printf("%d\n", count);
  return count == 0;
}
