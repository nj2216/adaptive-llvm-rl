#include <stdio.h>

#define N 160

int main(void) {
  static double input[N][N], output[N][N];
  const double kernel[3][3] = {{0.1, 0.2, 0.1}, {0.2, 0.8, 0.2}, {0.1, 0.2, 0.1}};
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      input[i][j] = (double)((i * 17 + j * 29) % 101) / 17.0;
    }
  }
  for (int i = 1; i < N - 1; ++i) {
    for (int j = 1; j < N - 1; ++j) {
      double sum = 0.0;
      for (int row = -1; row <= 1; ++row) {
        for (int column = -1; column <= 1; ++column) {
          sum += input[i + row][j + column] * kernel[row + 1][column + 1];
        }
      }
      output[i][j] = sum;
    }
  }
  printf("%.6f\n", output[31][47] + output[111][79]);
  return 0;
}
