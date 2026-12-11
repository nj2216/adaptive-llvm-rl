#include <stdio.h>

#define N 12000

static void sift_down(int *values, int root, int end) {
  while (root * 2 + 1 <= end) {
    int child = root * 2 + 1;
    if (child + 1 <= end && values[child] < values[child + 1]) {
      ++child;
    }
    if (values[root] >= values[child]) {
      return;
    }
    int temporary = values[root];
    values[root] = values[child];
    values[child] = temporary;
    root = child;
  }
}

int main(void) {
  static int values[N];
  for (int i = 0; i < N; ++i) {
    values[i] = (i * 1103515245 + 12345) & 0x7fffffff;
  }
  for (int root = (N - 2) / 2; root >= 0; --root) {
    sift_down(values, root, N - 1);
  }
  for (int end = N - 1; end > 0; --end) {
    int temporary = values[0];
    values[0] = values[end];
    values[end] = temporary;
    sift_down(values, 0, end - 1);
  }
  printf("%d %d %d\n", values[0], values[N / 2], values[N - 1]);
  return 0;
}
