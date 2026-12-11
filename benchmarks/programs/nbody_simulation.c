#include <math.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define BODIES (64 * WORKLOAD_SCALE)
#define STEPS 240

int main(void) {
  static double x[BODIES], y[BODIES], z[BODIES];
  static double vx[BODIES], vy[BODIES], vz[BODIES];
  static double ax[BODIES], ay[BODIES], az[BODIES];
  for (int body = 0; body < BODIES; ++body) {
    x[body] = (double)((body * 31) % 101 - 50) / 11.0;
    y[body] = (double)((body * 47) % 103 - 51) / 13.0;
    z[body] = (double)((body * 59) % 107 - 53) / 17.0;
    vx[body] = (double)((body * 13) % 29 - 14) / 100.0;
    vy[body] = (double)((body * 17) % 31 - 15) / 100.0;
    vz[body] = (double)((body * 19) % 37 - 18) / 100.0;
  }
  for (int step = 0; step < STEPS; ++step) {
    for (int body = 0; body < BODIES; ++body) {
      ax[body] = ay[body] = az[body] = 0.0;
      for (int other = 0; other < BODIES; ++other) {
        if (body == other) {
          continue;
        }
        double dx = x[other] - x[body];
        double dy = y[other] - y[body];
        double dz = z[other] - z[body];
        double squared = dx * dx + dy * dy + dz * dz + 0.01;
        double inverse = 1.0 / sqrt(squared * squared * squared);
        ax[body] += dx * inverse;
        ay[body] += dy * inverse;
        az[body] += dz * inverse;
      }
    }
    for (int body = 0; body < BODIES; ++body) {
      vx[body] += ax[body] * 0.001;
      vy[body] += ay[body] * 0.001;
      vz[body] += az[body] * 0.001;
      x[body] += vx[body];
      y[body] += vy[body];
      z[body] += vz[body];
    }
  }
  double checksum = 0.0;
  for (int body = 0; body < BODIES; ++body) {
    checksum += x[body] * (body + 1) + y[body] - z[body];
  }
  printf("%.8f\n", checksum);
  return 0;
}
