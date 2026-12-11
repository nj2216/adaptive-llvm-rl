#include <stdio.h>

#define N 32768
#define QUERIES 100000

int main(void) {
  static int values[N];
  for (int i = 0; i < N; ++i) {
    values[i] = i * 3;
  }
  int found = 0;
  for (int query = 0; query < QUERIES; ++query) {
    int target = ((query * 7919) % (N * 3));
    int low = 0;
    int high = N - 1;
    while (low <= high) {
      int middle = low + (high - low) / 2;
      if (values[middle] == target) {
        ++found;
        break;
      }
      if (values[middle] < target) {
        low = middle + 1;
      } else {
        high = middle - 1;
      }
    }
  }
  printf("%d\n", found);
  return 0;
}
