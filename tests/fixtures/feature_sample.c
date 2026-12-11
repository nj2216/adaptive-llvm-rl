static int affine_sum(int n) {
  int result = 0;
  for (int i = 0; i < n; ++i) {
    result += i * 3;
  }
  return result;
}

int main(void) {
  return affine_sum(10) == 135 ? 0 : 1;
}
