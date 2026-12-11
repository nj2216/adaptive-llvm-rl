#include <limits.h>
#include <stdio.h>

#define N 512
#define DEGREE 8

int main(void) {
  static unsigned weights[N][DEGREE];
  unsigned distance[N];
  unsigned char visited[N] = {0};
  for (int i = 0; i < N; ++i) {
    distance[i] = UINT_MAX;
    for (int edge = 0; edge < DEGREE; ++edge) {
      weights[i][edge] = (unsigned)((i * 13 + edge * 7) % 53 + 1);
    }
  }
  distance[0] = 0;
  for (int step = 0; step < N; ++step) {
    int selected = -1;
    for (int i = 0; i < N; ++i) {
      if (!visited[i] && (selected < 0 || distance[i] < distance[selected])) {
        selected = i;
      }
    }
    if (selected < 0 || distance[selected] == UINT_MAX) {
      break;
    }
    visited[selected] = 1;
    for (int edge = 0; edge < DEGREE; ++edge) {
      int neighbor = (selected * 17 + edge * 31) % N;
      unsigned candidate = distance[selected] + weights[selected][edge];
      if (candidate < distance[neighbor]) {
        distance[neighbor] = candidate;
      }
    }
  }
  printf("%u %u\n", distance[N - 1], distance[N / 2]);
  return 0;
}
