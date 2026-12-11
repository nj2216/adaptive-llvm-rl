#include <stdio.h>

#define N 40000

static int values[N], temporary[N];

static void merge_sort(int low, int high) {
  if (high - low < 2) {
    return;
  }
  int middle = low + (high - low) / 2;
  merge_sort(low, middle);
  merge_sort(middle, high);
  int left = low;
  int right = middle;
  for (int output = low; output < high; ++output) {
    if (right >= high || (left < middle && values[left] <= values[right])) {
      temporary[output] = values[left++];
    } else {
      temporary[output] = values[right++];
    }
  }
  for (int i = low; i < high; ++i) {
    values[i] = temporary[i];
  }
}

int main(void) {
  for (int i = 0; i < N; ++i) {
    values[i] = (i * 48271) % 2147483647;
  }
  merge_sort(0, N);
  printf("%d %d %d\n", values[0], values[N / 2], values[N - 1]);
  return 0;
}
