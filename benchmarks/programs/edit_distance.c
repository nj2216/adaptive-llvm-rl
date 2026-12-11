#include <stdio.h>
#include <string.h>

#define N 1800

static char left[N + 1], right[N + 1];
static unsigned previous[N + 1], current[N + 1];

static unsigned minimum(unsigned a, unsigned b, unsigned c) {
  unsigned value = a < b ? a : b;
  return value < c ? value : c;
}

int main(void) {
  for (int i = 0; i < N; ++i) {
    left[i] = (char)('a' + (i * 7 + i / 11) % 17);
    right[i] = (char)('a' + (i * 5 + i / 19 + (i % 5 == 0)) % 17);
  }
  for (int j = 0; j <= N; ++j) {
    previous[j] = (unsigned)j;
  }
  for (int i = 1; i <= N; ++i) {
    current[0] = (unsigned)i;
    for (int j = 1; j <= N; ++j) {
      unsigned substitution = previous[j - 1] + (left[i - 1] != right[j - 1]);
      current[j] = minimum(previous[j] + 1, current[j - 1] + 1, substitution);
    }
    for (int j = 0; j <= N; ++j) {
      previous[j] = current[j];
    }
  }
  printf("%u\n", previous[N]);
  return 0;
}
