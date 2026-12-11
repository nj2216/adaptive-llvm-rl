#include <math.h>
#include <stdio.h>

#define N 1200

int main(void) {
  static double x[N], y[N], vx[N], vy[N];
  for (int i = 0; i < N; ++i) {
    x[i] = (double)(i % 37) * 0.7;
    y[i] = (double)((i * 19) % 43) * 0.5;
    vx[i] = (double)(i % 5) * 0.01;
    vy[i] = (double)(i % 7) * 0.01;
  }
  for (int i = 0; i < N; ++i) {
    double ax = 0.0;
    double ay = 0.0;
    for (int j = 0; j < N; ++j) {
      if (i != j) {
        double dx = x[j] - x[i];
        double dy = y[j] - y[i];
        double distance = sqrt(dx * dx + dy * dy + 0.01);
        double scale = 1.0 / (distance * distance * distance);
        ax += dx * scale;
        ay += dy * scale;
      }
    }
    vx[i] += ax * 0.0001;
    vy[i] += ay * 0.0001;
  }
  printf("%.6f %.6f\n", vx[17], vy[83]);
  return 0;
}
