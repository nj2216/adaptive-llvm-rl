#include <stdio.h>

#define ROWS 12000
#define STRIDE 37

int main(void) {
  static int columns[ROWS * STRIDE];
  static double values[ROWS * STRIDE], vector[ROWS];
  static double output[ROWS];
  for (int row = 0; row < ROWS; ++row) {
    vector[row] = (double)(row % 29) * 0.25;
    for (int entry = 0; entry < STRIDE; ++entry) {
      int offset = row * STRIDE + entry;
      columns[offset] = (row * 17 + entry * 101) % ROWS;
      values[offset] = (double)((row + entry * 3) % 23) / 11.0;
    }
  }
  for (int row = 0; row < ROWS; ++row) {
    double total = 0.0;
    for (int entry = 0; entry < STRIDE; ++entry) {
      int offset = row * STRIDE + entry;
      total += values[offset] * vector[columns[offset]];
    }
    output[row] = total;
  }
  printf("%.6f\n", output[117] + output[913] + output[10931]);
  return 0;
}
