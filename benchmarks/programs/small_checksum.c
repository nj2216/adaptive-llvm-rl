#include <stdio.h>

int main(void) {
  unsigned value = 2166136261u;
  for (int i = 0; i < 24; ++i) {
    value ^= (unsigned)(i * 17 + 3);
    value *= 16777619u;
  }
  printf("%u\n", value);
  return 0;
}
