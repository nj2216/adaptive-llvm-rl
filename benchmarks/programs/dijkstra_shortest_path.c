#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define VERTICES (360 * WORKLOAD_SCALE)

int main(void) {
  static unsigned weight[VERTICES][VERTICES];
  static uint32_t distance[VERTICES];
  static bool visited[VERTICES];
  for (int row = 0; row < VERTICES; ++row) {
    for (int column = 0; column < VERTICES; ++column) {
      unsigned delta = (unsigned)(row * 31 + column * 17) % 29u;
      weight[row][column] =
          row == column ? 0u : (delta < 8u ? delta + 1u : UINT_MAX / 4u);
    }
  }
  for (int vertex = 0; vertex < VERTICES; ++vertex) {
    distance[vertex] = UINT32_C(0x7fffffff);
  }
  distance[0] = 0;
  for (int iteration = 0; iteration < VERTICES; ++iteration) {
    int selected = -1;
    for (int vertex = 0; vertex < VERTICES; ++vertex) {
      if (!visited[vertex] &&
          (selected < 0 || distance[vertex] < distance[selected])) {
        selected = vertex;
      }
    }
    if (selected < 0 || distance[selected] == UINT32_C(0x7fffffff)) {
      break;
    }
    visited[selected] = true;
    for (int vertex = 0; vertex < VERTICES; ++vertex) {
      uint32_t candidate = distance[selected] + weight[selected][vertex];
      if (!visited[vertex] && weight[selected][vertex] < UINT_MAX / 4u &&
          candidate < distance[vertex]) {
        distance[vertex] = candidate;
      }
    }
  }
  uint64_t checksum = 0;
  for (int vertex = 0; vertex < VERTICES; ++vertex) {
    checksum += (uint64_t)distance[vertex] * (uint64_t)(vertex + 1u);
  }
  printf("%" PRIu64 "\n", checksum);
  return 0;
}
