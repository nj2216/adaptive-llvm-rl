#include <stdio.h>

#define N 180
#define STEPS 40

int main(void) {
  static double grid[N][N], next[N][N];
  grid[N / 2][N / 2] = 100.0;
  for (int step = 0; step < STEPS; ++step) {
    for (int i = 1; i < N - 1; ++i) {
      for (int j = 1; j < N - 1; ++j) {
        next[i][j] = grid[i][j] + 0.16 * (grid[i - 1][j] + grid[i + 1][j] + grid[i][j - 1] + grid[i][j + 1] - 4.0 * grid[i][j]);
      }
    }
    for (int i = 1; i < N - 1; ++i) {
      for (int j = 1; j < N - 1; ++j) {
        grid[i][j] = next[i][j];
      }
    }
  }
  printf("%.6f\n", grid[N / 2][N / 2]);
  return 0;
}
