#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif
#define LIMIT (2000000 * WORKLOAD_SCALE)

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
  for (int value = 0; value < LIMIT; ++value) {
    count += is_prime(value);
  }
  printf("%d\n", count);
  return count == 0;
}
