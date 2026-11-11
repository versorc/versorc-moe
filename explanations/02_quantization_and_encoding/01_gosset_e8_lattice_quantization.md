# Gosset $E_8$ Lattice Quantization and Conway-Sloane Decoding

> **STATUS — ARCHIVED — not E8.** The "E8" codebook is 128 even-parity ±1 sign vectors (a 7-bit hypercube sign code), and the shipped INT4 encoder does not use it. Audit Stage 3 still asserts its contents.


## 1. Geometry of the Exceptional Lattice $E_8$

The Gosset lattice $E_8 \subset \mathbb{R}^8$ is the densest known sphere packing in 8 dimensions (proved by Maryna Viazovska, 2016). It is an even, unimodular lattice with kissing number $\tau = 240$.

Mathematically, $E_8$ is defined as the union of the checkerboard lattice $D_8$ and its half-integer translate:
$$E_8 = D_8 \cup \left(D_8 + \frac{1}{2} \mathbf{1}_8\right)$$
where:
$$D_8 = \left\{ x \in \mathbb{Z}^8 : \sum_{i=1}^8 x_i \equiv 0 \pmod 2 \right\}$$
$$D_8 + \frac{1}{2} \mathbf{1}_8 = \left\{ x \in \left(\mathbb{Z} + \frac{1}{2}\right)^8 : \sum_{i=1}^8 x_i \equiv 0 \pmod 2 \right\}$$

### 1.1. Optimal Quantization in 8 Dimensions

In standard scalar quantization, vectors are projected onto hypercubes ($\mathbb{Z}^d$), suffering from substantial quantization error ("cubic corner waste"). The Voronoi cell of the $E_8$ lattice achieves the minimum second moment of inertia:
$$G(E_8) \approx 0.071682$$
representing an asymptotic quantization efficiency gain of $0.65\text{ dB}$ (or $\approx 1.5$ bits per dimension) over scalar uniform quantization.

---

## 2. Conway-Sloane Fast Lattice Decoding ($O(d)$)

To quantize a continuous floating-point vector $x \in \mathbb{R}^8$ with scaling factor $s$, VersorC implements the Conway and Sloane (1982) nearest-lattice-point algorithm:

```
Algorithm Conway-Sloane-E8(x, s):
  1. Scaled vector: y = x / s
  
  2. Candidate p1 in D8:
     Round each component y_i to nearest integer: f_i = round(y_i)
     Compute parity: sum_f = sum(f_i)
     If sum_f is odd:
       Find index k with largest rounding error |y_k - f_k|
       Adjust f_k = f_k + sign(y_k - f_k)
     Candidate p1 = f
     
  3. Candidate p2 in D8 + 0.5 * 1:
     Shift vector: y' = y - 0.5 * 1
     Round to integers: f'_i = round(y'_i)
     If sum(f'_i) is odd:
       Adjust coordinate with largest rounding error
     Candidate p2 = f' + 0.5 * 1
     
  4. Selection:
     Compute squared errors: e1 = ||y - p1||^2, e2 = ||y - p2||^2
     If e1 <= e2: return p1
     Else:        return p2
```
This projection executes in strict $O(d)$ time without iterative search or codebook distance loops.

---

## 3. Nibble Bijection and L1d Codebook Residency

To minimize memory footprint and enable AVX2 vectorized decoding:
1. Each 8-dimensional point $p \in E_8$ is decomposed into 4 two-dimensional sub-vectors:
   $$\mathbb{R}^8 \cong \mathbb{R}^2 \times \mathbb{R}^2 \times \mathbb{R}^2 \times \mathbb{R}^2$$
2. Each 2D sub-vector $(w_0, w_1)$ is mapped bijectively to a 4-bit nibble $i \in [0, 15]$ representing coordinates in $\{-1.0, -0.5, 0.0, 0.5\}$.
3. Two nibbles are packed per byte, achieving **0.5 bytes per dimension** (4 bits/weight) for the $W_{\text{down}}$ cold stratum.
4. The decoding table occupies exactly **1,024 bytes (1 KiB)**, fitting permanently within the 32 KiB L1 data cache (L1d) of modern Zen/Intel cores with zero eviction probability.
