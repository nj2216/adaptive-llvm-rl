#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define POINTS (262144 * WORKLOAD_SCALE)
#define COEFFICIENTS 64

int main(void) {
  static double coefficients[COEFFICIENTS];
  for (int index = 0; index < COEFFICIENTS; ++index) {
    coefficients[index] =
        (double)(((index * 37 + 11) % 101) - 50) / (double)(index + 1);
  }
  double checksum = 0.0;
  for (int point = 0; point < POINTS; ++point) {
    double value = (double)((point * 29) % 251 - 125) / 256.0;
    double result = 0.0;
    for (int index = COEFFICIENTS - 1; index >= 0; --index) {
      result = result * value + coefficients[index];
    }
    checksum += result * (double)(point % 13 + 1);
  }
  printf("%.8f\n", checksum);
  return 0;
}
