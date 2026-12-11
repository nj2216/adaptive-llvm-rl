#include <stdio.h>

int main(void) {
  unsigned long long values[80] = {0, 1};
  for (int i = 2; i < 80; ++i) {
    values[i] = values[i - 1] + values[i - 2];
  }
  unsigned long long checksum = 0;
  for (int repeat = 0; repeat < 10000; ++repeat) {
    for (int i = 0; i < 80; ++i) {
      checksum += (values[i] ^ (unsigned long long)(i * 31)) + repeat;
    }
  }
  printf("%llu\n", checksum);
  return 0;
}
