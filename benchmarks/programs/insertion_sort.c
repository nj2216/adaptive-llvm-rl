#include <stdio.h>

#define N 4096

int main(void) {
  static int values[N];
  for (int i = 0; i < N; ++i) {
    values[i] = (i * 1103515245 + 12345) & 0x7fff;
  }
  for (int i = 1; i < N; ++i) {
    int value = values[i];
    int j = i;
    while (j > 0 && values[j - 1] > value) {
      values[j] = values[j - 1];
      --j;
    }
    values[j] = value;
  }
  printf("%d %d %d\n", values[0], values[N / 2], values[N - 1]);
  return 0;
}
