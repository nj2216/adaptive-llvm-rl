#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define N (240 * WORKLOAD_SCALE)

int main(void) {
  static double matrix[N][N];
  static double right_hand_side[N];
  static double solution[N];

  for (int row = 0; row < N; ++row) {
    double off_diagonal_sum = 0.0;
    for (int column = 0; column < N; ++column) {
      double value = (double)(((row + 1u) * 17u + (column + 1u) * 5u) % 29u);
      matrix[row][column] = value;
      off_diagonal_sum += value;
    }
    matrix[row][row] = off_diagonal_sum + (double)(N + 1);
    right_hand_side[row] = (double)((row * 13 + 7) % 101);
  }

  for (int pivot = 0; pivot < N; ++pivot) {
    for (int row = pivot + 1; row < N; ++row) {
      double factor = matrix[row][pivot] / matrix[pivot][pivot];
      for (int column = pivot + 1; column < N; ++column) {
        matrix[row][column] -= factor * matrix[pivot][column];
      }
      right_hand_side[row] -= factor * right_hand_side[pivot];
    }
  }
  for (int row = N - 1; row >= 0; --row) {
    double value = right_hand_side[row];
    for (int column = row + 1; column < N; ++column) {
      value -= matrix[row][column] * solution[column];
    }
    solution[row] = value / matrix[row][row];
  }

  double checksum = 0.0;
  for (int index = 0; index < N; ++index) {
    checksum = checksum * 1.25 + solution[index] * (double)(index + 1);
  }
  printf("%.8f\n", checksum);
  return 0;
}
