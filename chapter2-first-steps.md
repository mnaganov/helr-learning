# 2 First Steps

## 2.2 Installing and starting

```haskell
λ> 2+3*4
14
λ> (2+3)*4
20
λ> sqrt (3^2+4^2)
5.0
```

```elisp
(+ 2 (* 3 4))
14
(* (+ 2 3) 4)
20
(sqrt (+ (expt 3 2) (expt 4 2)))
5.0
```

```rust
>> 2+3*4
14
>> (2+3)*4
20
>> (3.0_f64.powi(2) + 4.0_f64.powi(2)).sqrt()
5.0
>> 3.0_f64.hypot(4.0)
5.0
```

**Note:** number types must be specified when ambiguous; it's enough to annotate
the number the method is called on.

## 2.3 Standard prelude

```haskell
λ> head [1,2,3,4,5]
1
λ> tail [1,2,3,4,5]
[2,3,4,5]
λ> [1,2,3,4,5] !! 2
3
λ> take 3 [1,2,3,4,5]
[1,2,3]
λ> drop 3 [1,2,3,4,5]
[4,5]
λ> length [1,2,3,4,5]
5
λ> sum [1,2,3,4,5]
15
λ> product [1,2,3,4,5]
120
λ> [1,2,3] ++ [4,5]
[1,2,3,4,5]
λ> reverse [1,2,3,4,5]
[5,4,3,2,1]
```

```elisp
(car '(1 2 3 4 5))
1
(cdr '(1 2 3 4 5))
(2 3 4 5)
(nth 2 '(1 2 3 4 5))
3
(elt '(1 2 3 4 5) 2)
3
(take 3 '(1 2 3 4 5))
(1 2 3)
(seq-take '(1 2 3 4 5) 3)
(1 2 3)
(nthcdr 3 '(1 2 3 4 5))
(4 5)
(length '(1 2 3 4 5))
5
(apply '+ '(1 2 3 4 5))
15
(seq-reduce #'+ '(1 2 3 4 5) 0)
15
(seq-reduce (function +) '(1 2 3 4 5) 0)
15
```

**Note:** The syntax `#'` is a short hand for the `function` special
form. This form informs the compiler that its argument is a function
and can be byte-compiled. It also checks that the function actually
exists.

```elisp
;; from dash.el
(-sum '(1 2 3 4 5))
15
(apply '* '(1 2 3 4 5))
120
(seq-reduce #'* '(1 2 3 4 5) 1)
120
;; from dash.el
(-product '(1 2 3 4 5))
120
(append '(1 2) '(3 4 5))
(1 2 3 4 5)
(reverse '(1 2 3 4 5))
(5 4 3 2 1)
```

```rust
>> [1,2,3,4,5].first()
Some(1)
>> [1,2,3,4,5].split_first().unwrap().1
[2, 3, 4, 5]
>> [1,2,3,4,5].get(2)
Some(3)
>> [1,2,3,4,5][2]
3
>> [1,2,3,4,5][..3]
[1, 2, 3]
>> [1,2,3,4,5][3..]
[4, 5]
>> [1,2,3,4,5].len()
5
>> [1,2,3,4,5].iter().sum::<i32>()
15
>> [1,2,3,4,5].iter().product::<i32>()
120
>> [&[1,2] as &[i32], &[3,4,5]].concat()
[1, 2, 3, 4, 5]
>> [1,2,3,4,5].into_iter().rev().collect::<Vec<_>>()
[5, 4, 3, 2, 1]
>> { let mut a = [1,2,3,4,5]; a.reverse(); a }
[5, 4, 3, 2, 1]
```

**Notes:**

1.  There are methods that return `Some|None` to work around an invalid input
    (e.g. out-of-range index), and methods that cause a panic condition in that
    case. To extract the value from `Some` we use `unwrap()`.
2.  Plain `[1,2,3,4,5]` is an array type. Arrays and vectors (`Vec` type) share
    all the methods of a slice type, while vectors have methods that can change
    the size.
3.  `split_first()` returns head and tail as a tuple with fields accessed by
    `.0`, `.1`.
4.  In Rust, `&[1, 2]` produces a reference to an array of 2 elements, which has
    a different type than a reference to an array of 3 elements. After
    converting this reference to a reference to a slice of any length `&[i32]`,
    all other array elements are automatically converted to the same type
    ("unsized coercion").
5.  Unlike `iter()`, on an array or `Vec`, `into_iter()` gives values
    themselves.

`chapter2-test.hs`
```haskell
double x = x + x
quadruple x = double (double x)
factorial n = product [1..n]
average ns = sum ns `div` length ns
```

```haskell
λ> quadruple 10
40
λ> take (double 2) [1,2,3,4,5]
[1,2,3,4]
λ> factorial 10
3628800
λ> average [1,2,3,4,5]
3
```

`chapter2-test.el`
```elisp
(require 'dash)

(defun double (x) (+ x x))
(defun quadruple (x) (double (double x)))
(defun factorial (n) (-product (number-sequence 1 n)))
(defun average (ns) (/ (-sum ns) (length ns)))
```

**Note:** There is no `div` operation in elisp, however the division returns an
integer if all the arguments are integers.

```elisp
(quadruple 10)
40
(take (double 2) '(1 2 3 4 5))
(1 2 3 4)
(factorial 10)
3628800
(average '(1 2 3 4 5))
3
```

`chapter2-test.rs`
```rust
fn double<T: std::ops::Add<Output=T> + Copy>(x: T) -> T { x + x }
fn quadruple<T: std::ops::Add<Output=T> + Copy>(x: T) -> T { double(double(x)) }
fn factorial(n: u64) -> u64 { (1..=n).product() }
fn average(ns: &[i32]) -> i32 { ns.iter().sum::<i32>() / ns.len() as i32 }
```

**Notes:**

1.  Functions `double` and `quadruple` are defined to be as generic as possible.
    In `average` the issue is that `len()` returns `usize` type, and it can not
    be used in a division with other integer types.
2.  In Haskell, `div` rounds down, in Rust `/` rounds towards zero. Because of
    that, the results of `average` will be different on arrays with elements
    summing into a negative number.

```rust
>> quadruple(10)
40
>> [1,2,3,4,5][..double(2)]
[1, 2, 3, 4]
>> factorial(10)
3628800
>> average(&[1,2,3,4,5])
3
```

**Note:** A "borrow" (`&`) must be used because `average` takes a "slice".

## 2.7 Exercises

```haskell
λ> last xs = xs !! (length xs - 1)
λ> last [1,2,3,4,5]
5
λ> last xs = head (reverse xs)
λ> last [1,2,3,4,5]
5

λ> init xs = take (length xs - 1) xs
λ> init [1,2,3,4,5]
[1,2,3,4]
λ> init xs = reverse (tail (reverse xs))
λ> init [1,2,3,4,5]
[1,2,3,4]
```

```elisp
(defun last (xs) (nth (- (length xs) 1) xs))
(last '(1 2 3 4 5))
5
(defun last (xs) (car (reverse xs)))
(last '(1 2 3 4 5))
5

(defun init (xs) (take (- (length xs) 1) xs))
(init '(1 2 3 4 5))
(1 2 3 4)
(defun init (xs) (reverse (cdr (reverse xs))))
(init '(1 2 3 4 5))
(1 2 3 4)
```

```rust
>> fn last<T>(xs: &[T]) -> &T { &xs[xs.len()-1] }
>> last(&[1,2,3,4,5])
5
>> fn last_b<T>(xs: &[T]) -> &T { xs.last().unwrap() }
>> last_b(&[1,2,3,4,5])
5
>> fn last_r<T>(xs: &[T]) -> &T { xs.iter().rev().next().unwrap() }
>> last_r(&[1,2,3,4,5])
5
>> fn init<T>(xs: &[T]) -> &[T] { &xs[..xs.len()-1] }
>> init(&[1,2,3,4,5])
[1, 2, 3, 4]
>> fn init_b<T>(xs: &[T]) -> &[T] { xs.split_last().unwrap().1 }
>> init_b(&[1,2,3,4,5])
[1, 2, 3, 4]
>> fn init_r<T>(xs: &[T]) -> Vec<&T> { xs.iter().rev().skip(1).rev().collect() }
>> init_r(&[1,2,3,4,5])
[1, 2, 3, 4]
```
