# 7 Higher-Order functions

## 7.1 Basic concepts

```haskell
add :: Int -> Int -> Int
add x y = x + y

addL :: Int -> (Int -> Int)
addL = \x -> (\y -> x + y)

λ> add 1 2
3
λ> addL 1 2
3

twice :: (a -> a) -> a -> a
twice f x = f (f x)

λ> twice (*2) 3
12
λ> twice reverse [1,2,3]
[1,2,3]
```

```elisp
(defun add (x y)
  (+ x y))
(add 1 2)
3

(defun addL (x)
  (lambda (y) (+ x y)))
(addL 1)
(closure ((x . 1)) (y) (+ x y))
((addL 1) 2) ;; does not work because the first term must be a function name
(funcall (addL 1) 2)
3
(defalias 'addL1 (addL 1))
(addL1 2)
3

(defun twice (f x)
  (funcall f (funcall f x)))
(twice 'addL1 3)
5
(twice (apply-partially '* 2) 3)
12
(twice 'reverse '(1 2 3))
(1 2 3)
```

```rust
>> fn add(x: i32, y: i32) -> i32 { x + y }
>> add(1, 2)
3
>> fn add_l(x: i32) -> impl Fn(i32) -> i32 { move |y| x + y }
>> add_l(1)(2)
3

>> fn twice<T, F>(f: F, x: T) -> T where F: Fn(T) -> T { f(f(x)) }
>> twice(|x| 2 * x, 3)
12
>> twice(|mut arr| { arr.reverse(); arr }, [1,2,3])
[1, 2, 3]
>> twice(|vec| vec.into_iter().rev().collect(), vec![1,2,3])
[1, 2, 3]
```

## 7.2 Processing lists

```haskell
mapL :: (a -> b) -> [a] -> [b]
mapL f xs = [f x | x <- xs]

λ> mapL (+1) [1,3,5,7]
[2,4,6,8]

λ> mapL even [1,2,3,4]
[False,True,False,True]

λ> mapL reverse ["abc","def","ghi"]
["cba","fed","ihg"]

λ> mapL (mapL (+1)) [[1,2,3],[4,5]]
[[2,3,4],[5,6]]

mapR :: (a -> b) -> [a] -> [b]
mapR f [] = []
mapR f (x:xs) = f x : mapR f xs

filterL :: (a -> Bool) -> [a] -> [a]
filterL p xs = [x | x <- xs, p x]

λ> filterL even [1..10]
[2,4,6,8,10]

λ> filterL (> 5) [1..10]
[6,7,8,9,10]

λ> filterL (/= ' ') "abc def ghi"
"abcdefghi"

filterR :: (a -> Bool) -> [a] -> [a]
filterR p []                 = []
filterR p (x:xs) | p x       = x : filterR p xs
                 | otherwise = filterR p xs

sumsqreven :: [Int] -> Int
sumsqreven ns = sum (mapL (^2) (filterL even ns))

λ> sumsqreven [1,2,3,4,5]
20

λ> all even [2,4,6,8]
True

λ> any odd [2,4,6,8]
False

λ> takeWhile even [2,4,6,7,8]
[2,4,6]

λ> dropWhile odd [1,3,5,6,7]
[6,7]
```

```elisp
(defun my-map/r (f l)
  (pcase l
    ('() ())
    (`(,x . ,xs) (cons (funcall f x) (my-map/r f xs)))))
(my-map/r 'addL1 '(1 3 5 7))
(2 4 6 8)
(my-map/r 'even '(1 2 3 4))
(nil t nil t)
(my-map/r 'reverse '("abc" "def" "ghi"))
("cba" "fed" "ihg")
(my-map/r (apply-partially 'my-map/r 'addL1) '((1 2 3) (4 5)))
((2 3 4) (5 6))

(defun filter/r (p l)
  (pcase l
    ('() ())
    (`(,x . ,xs) (if (funcall p x) (cons x (filter/r p xs)) (filter/r p xs)))))
(filter/r 'even (number-sequence 1 10))
(2 4 6 8 10)
(filter/r (lambda (x) (> x 5)) (number-sequence 1 10))
(6 7 8 9 10)
```

**Note:** Only the recursive versions are implemented because there is no
direct equivalent for Haskell generators in Elisp. See the note in
[Chapter 5](chapter5-list-comprehensions.html) about `generator.el`.

```elisp
(require 'dash)

(defun sumsqreven (ns)
  (-sum (my-map/r (lambda (x) (* x x)) (filter/r 'even ns))))
(sumsqreven '(1 2 3 4 5))
20

(-all? 'even '(2 4 6 8))
t
(-any 'odd '(2 4 6 8))
nil
(seq-take-while 'even '(2 4 6 7 8))
(2 4 6)
(seq-drop-while 'odd '(1 3 5 6 7))
(6 7)
```

In [Chapter 5](chapter5-list-comprehensions.html) we were using the function
`map` for emulating list comprehensions in Rust. Since it is pointless to
implement `map` via itself, we implement it using `for` loop:

**Note:** Rust uses `snake_case` for function and variable names, and the
compiler warns about names like `mapL` (the `non_snake_case` lint, `evcxr` only
shows warnings when compilation fails). Thus, in Rust code we convert Haskell
names into snake case, for example, `mapL` becomes `map_l`, and `foldrR` becomes
`foldr_r`.

```rust
>> fn even(n: &i32) -> bool { n % 2 == 0 }
>> fn odd(n: &i32) -> bool { n % 2 != 0 }

>> fn map_l<T, S, F>(f: F, xs: &[T]) -> Vec<S> where F: Fn(&T) -> S { let mut r: Vec<S> = Vec::with_capacity(xs.len()); for x in xs { r.push(f(x)); } r }
>> map_l(|x| 1+x, &[1,3,5,7])
[2, 4, 6, 8]

>> map_l(even, &[1,2,3,4])
[false, true, false, true]

>> fn reverse_string_by_chars(s: &str) -> String { s.chars().rev().collect::<String>() }
>> map_l(|s| reverse_string_by_chars(s), &["abc","def","ghi"])
["cba", "fed", "ihg"]
```

**Note:** Passing `reverse_string_by_chars` directly to `map_l` makes the
compiler infer `T = str` from its signature, so `xs` is expected to be `&[str]`.
However, `str` has no size known at compilation time, and slice elements must be
sized, so `[str]` is not a valid type. When we wrap `reverse_string_by_chars`
into a closure, two things happen: `T` is inferred from the array as `&str`, and
inside the closure body the call site applies *deref coercion*, converting
`&&str` into `&str`. Coercions never happen when matching a function against a
trait bound like `Fn(&T) -> S`.

```rust
>> map_l(|l| { map_l(|x| 1+x, l) }, &[vec![1,2,3],vec![4,5]])
[[2, 3, 4], [5, 6]]

>> fn map_r<T, S, F>(f: F, v: &[T]) -> Vec<S> where F: Fn(&T) -> S { match v { [] => vec![], [x, xs @ ..] => { let mut r = vec![f(x)]; r.extend(map_r(f, xs)); r } } }

>> fn filter_l<T: Copy, P>(p: P, xs: &[T]) -> Vec<T> where P: Fn(&T) -> bool { let mut r: Vec<T> = Vec::with_capacity(xs.len()); for x in xs { if p(x) { r.push(*x); } } r }

>> filter_l(even, &(1..=10).collect::<Vec<_>>())
[2, 4, 6, 8, 10]
>> filter_l(|&x| { x > 5 }, &(1..=10).collect::<Vec<_>>())
[6, 7, 8, 9, 10]
>> filter_l(|&c| c != ' ', &"abc def ghi".chars().collect::<Vec<_>>()).iter().collect::<String>()
"abcdefghi"

>> fn filter_r<T: Clone, P>(p: P, v: &[T]) -> Vec<T> where P: Fn(&T) -> bool { match v { [] => vec![], [x, xs @ ..] if p(x) => [vec![x.clone()], filter_r(p, xs)].concat(), [_, xs @ ..] => filter_r(p, xs) } }
>> filter_r(|&x| { x > 5 }, &(1..=10).collect::<Vec<_>>())
[6, 7, 8, 9, 10]

>> fn sumsqreven(ns: &[i32]) -> i32 { map_r(|x| { x*x }, &filter_r(even, ns)).iter().sum() }
>> sumsqreven(&[1,2,3,4,5])
20

>> [2,4,6,8].iter().all(even)
true
>> [2,4,6,8].iter().any(odd)
false
>> [2,4,6,7,8].iter().take_while(|x| even(x)).collect::<Vec<_>>()
[2, 4, 6]
>> [1,3,5,6,7].iter().skip_while(|x| odd(x)).collect::<Vec<_>>()
[6, 7]
```

## 7.3 The `foldr` function

```haskell
sumF :: Num a => [a] -> a
sumF = foldr (+) 0

λ> sumF [1,2,3,4,5]
15

productF :: Num a => [a] -> a
productF = foldr (*) 1

λ> productF [1,2,3,4,5]
120

orF :: [Bool] -> Bool
orF = foldr (||) False

λ> orF [True,False,True]
True

andF :: [Bool] -> Bool
andF = foldr (&&) True

λ> andF [True,False,True]
False

foldrR :: (a -> b -> b) -> b -> [a] -> b
foldrR f v [] = v
foldrR f v (x:xs) = f x (foldrR f v xs)

lengthF :: [a] -> Int
lengthF = foldr (\_ n -> 1+n) 0

λ> lengthF [3,2,4,5,1]
5

snoc :: a -> [a] -> [a]
snoc x xs = xs ++ [x]

reverseS :: [a] -> [a]
reverseS [] = []
reverseS (x:xs) = snoc x (reverseS xs)

λ> reverseS [3,2,4,5,1]
[1,5,4,2,3]

reverseF :: [a] -> [a]
reverseF = foldr snoc []
```

```elisp
(defun sum/sr (ns)
  (seq-reduce '+ ns 0))
(sum/sr '(1 2 3 4 5))
15
(defun sum/rf (ns)
  (-reduce-from '+ 0 ns))
(sum/rf '(1 2 3 4 5))
15
(defun sum/rd (ns)
  (-reduce '+ ns))
(sum/rd '(1 2 3 4 5))
15
(apply '+ '(1 2 3 4 5))
15
```

**Notes:**

1. The direct analog of `foldr` is `seq-reduce`. There is also an equivalent
   `-reduce-from` from the `dash` package which only differs in the order of
   parameters. However, the implementation of `sum` and the following functions
   can use the first element of the list as the "initial value", thus they can
   also be implemented via `-reduce`, also from `dash`.
2. Since the function `+` in Elisp naturally takes arbitrary number of
   arguments, the same result can be achieved by using `apply` with it directly
   (the function `apply` uses the last parameter as a list of arguments).

```elisp
(defun product/sr (ns)
  (seq-reduce '* ns 1))
(product/sr '(1 2 3 4 5))
120
(defun product/rf (ns)
  (-reduce-from '* 1 ns))
(product/rf '(1 2 3 4 5))
120
(defun product/rd (ns)
  (-reduce '* ns))
(product/rd '(1 2 3 4 5))
120
(apply '* '(1 2 3 4 5))
120

(defalias 'or/f (lambda (a b) (or a b)))
(defun or/sr (ns)
  (seq-reduce 'or/f ns nil))
(or/sr '(t nil t))
t
(defun or/rf (ns)
  (-reduce-from 'or/f nil ns))
(or/rf '(t nil t))
t
(defun or/rd (ns)
  (-reduce 'or/f ns))
(or/rd '(t nil t))
t
```

**Note:** In Elisp, `or` and `and` are "special forms" because they evaluate
their arguments "lazily". Because of that, neither can be used as a regular
function (including the use with `apply`). We have defined an alias for a two
parameter lambda which calls `or`.

```elisp
(defalias 'and/f (lambda (a b) (and a b)))
(defun and/sr (ns)
  (seq-reduce 'and/f ns t))
(and/sr '(t nil t))
nil
(defun and/rf (ns)
  (-reduce-from 'and/f t ns))
(and/rf '(t nil t))
nil
(defun and/rd (ns)
  (-reduce 'and/f ns))
(and/rd '(t nil t))
nil

(defun foldr/r (f v l)
  (pcase l
    ('() v)
    (`(,x . ,xs) (funcall f x (foldr/r f v xs)))))
(defalias 'sum/frr (lambda (l) (foldr/r '+ 0 l)))
(sum/frr '(1 2 3 4 5))
15

(defalias 'length/f (lambda (l) (foldr/r (lambda (_ n) (+ 1 n)) 0 l)))
(length/f '(3 2 4 5 1))
5

(defun snoc (x xs)
  (append xs (list x)))
(snoc 3 '(1 2))
(1 2 3)

(defalias 'reverse/f (lambda (l) (foldr/r 'snoc nil l)))
(reverse/f '(3 2 4 5 1))
(1 5 4 2 3)
```

```rust
>> fn sumf(ns: &[i32]) -> i32 { ns.iter().rfold(0, |acc, &x| acc + x) }
>> sumf(&[1,2,3,4,5])
15
```

**Note:** `rfold` is the right-associative version of `fold` which is
left-associative.

```rust
>> fn productf(ns: &[i32]) -> i32 { ns.iter().rfold(1, |acc, &x| acc * x) }
>> productf(&[1,2,3,4,5])
120

>> fn orf(bs: &[bool]) -> bool { bs.iter().rfold(false, |acc, &x| acc || x) }
>> orf(&[true,false,true])
true
>> fn andf(bs: &[bool]) -> bool { bs.iter().rfold(true, |acc, &x| acc && x) }
>> andf(&[true,false,true])
false

>> fn foldr_r<T, S, F>(s: S, f: F, v: &[T]) -> S where F: Fn(S, &T) -> S + Clone { match v { [] => s, [x, xs @ ..] => f(foldr_r(s, f.clone(), xs), x) } }
```

**Notes:**

1. The function parameter must be cloneable because `f` is still needed after
   the recursive call returns, so it can not be moved into that call, and
   passing it by reference, as in `foldr_r(..., &f, ...)`, creates infinite type
   recursion. The `foldl_r` function from the next section does not need this
   because there `f(s, x)` is evaluated before `f` is moved into the recursive
   call.
2. The order of parameters of the folding function matches the order used by
   Rust's `fold` and `rfold`, which is in reverse to the convention used by
   Haskell.

```rust
>> fn lengthf<T>(xs: &[T]) -> i32 { xs.iter().rfold(0, |acc, _| 1+acc) }
>> lengthf(&[3,2,4,5,1])
5

>> fn length_fr<T>(xs: &[T]) -> i32 { foldr_r(0, |acc,_| 1+acc, xs) }
>> length_fr::<i32>(&[])
0
>> length_fr(&[3,2,4,5,1])
5

>> fn snoc<T: Clone>(x: &T, xs: &[T]) -> Vec<T> { let mut v = xs.to_vec(); v.push(x.clone()); v }
>> fn reverse_s<T: Clone>(v: &[T]) -> Vec<T> { match v { [] => vec![], [x, xs @ ..] => snoc(x, &reverse_s(xs)) } }
>> reverse_s(&[3,2,4,5,1])
[1, 5, 4, 2, 3]

>> fn reverse_f<T: Clone>(v: &[T]) -> Vec<T> { foldr_r(vec![], |acc,x| {snoc(x, &acc)}, v) }
>> reverse_f(&[3,2,4,5,1])
[1, 5, 4, 2, 3]
```

## 7.4 The `foldl` function

```haskell
sumL :: Num a => [a] -> a
sumL = sum' 0
       where
          sum' v []     = v
          sum' v (x:xs) = sum' (v+x) xs

lengthL :: [a] -> Int
lengthL = foldl (\n _ -> n+1) 0

reverseL :: [a] -> [a]
reverseL = foldl (\xs x -> x:xs) []

foldlR :: (a -> b -> a) -> a -> [b] -> a
foldlR f v [] = v
foldlR f v (x:xs) = foldlR f (f v x) xs
```

```elisp
(defun sumL (v l)
  (pcase l
    ('() v)
    (`(,x . ,xs) (sumL (+ v x) xs))))
(defun sum/l (l) (sumL 0 l))
(sum/l '(1 2 3 4 5))
15

(defun foldl/r (f v l)
  (pcase l
    ('() v)
    (`(,x . ,xs) (foldl/r f (funcall f v x) xs))))

(defun length/l (l)
  (foldl/r (lambda (n _) (+ n 1)) 0 l))
(length/l '(3 2 4 5 1))
5

(defun reverse/l (l)
  (foldl/r (lambda (xs x) (cons x xs)) nil l))
(reverse/l '(3 2 4 5 1))
(1 5 4 2 3)
```

```rust
>> fn sum_l(v: &[i32]) -> i32 { fn sum(acc: i32, v: &[i32]) -> i32 { match v { [] => acc, [x, xs @ ..] => sum(acc + x, xs) } } sum(0, v) }
>> sum_l(&[1,2,3,4,5])
15

>> fn lengthfl<T>(xs: &[T]) -> i32 { xs.iter().fold(0, |acc, _| 1+acc) }
>> lengthfl(&[3,2,4,5,1])
5

>> fn foldl_r<T, S, F>(s: S, f: F, v: &[T]) -> S where F: Fn(S, &T) -> S { match v { [] => s, [x, xs @ ..] => foldl_r(f(s, x), f, xs) } }
>> fn length_fl<T>(xs: &[T]) -> i32 { foldl_r(0, |acc,_| 1+acc, xs) }
>> length_fl::<i32>(&[])
0
>> length_fl(&[3,2,4,5,1])
5

>> fn reverse_fl<T: Clone>(v: &[T]) -> Vec<T> { foldl_r(vec![], |mut acc,x| { acc.insert(0, x.clone()); acc }, v) }
>> reverse_fl(&[3,2,4,5,1])
[1, 5, 4, 2, 3]
```

**Notes:**

1. For the case when the element is "consed onto" unchanged accumulator,
   it is more ergonomic to explicitly mark the accumulator as mutable and use
   `insert` method.
2. This is O(n) per element, so O(n²) overall, while Haskell's `:` is O(1).

## 7.5 The composition operator

```haskell
comp :: (b -> c) -> (a -> b) -> (a -> c)
f `comp` g = \x -> f (g x)

compose :: [a -> a] -> (a -> a)
compose = foldr comp id

quadruple :: Num a => a -> a
quadruple = compose [(*2), (*2)]

λ> quadruple 3
12
```

**Note:** The `compose` function is *homogeneous*—it can only accept functions
of the same type; for example, `compose [length, (*2)] "abc"` is invalid.

```elisp
(defalias '2* (apply-partially '* 2))
(2* 3)
6

(defun comp (f g)
  (lambda (x) (funcall f (funcall g x))))
(funcall (comp '2* '1+) 1)
4

(defun id (x) x)
id
(funcall (comp '2* 'id) 3)
6

(defun compose (l)
  (lambda (x) (funcall (-reduce-from 'comp 'id l) x)))

(defalias 'quadruple (compose '(2* 2*)))
(quadruple 3)
12
```

**Note:** Using the function composition function `comp` via `funcall` or
`apply` does not make the code more readable vs. normal nested function
application. However, use of `defalias` helps.

```rust
>> fn comp<A, B, C, F, G>(f: F, g: G) -> impl FnOnce(A) -> C where F: FnOnce(B) -> C, G: FnOnce(A) -> B { move |x: A| f(g(x)) }
```

**Note:** Rust can not make the result of `comp` an `Fn` closure when the inputs
are `Fn`, and an `FnOnce` closure when they are `FnOnce`. We have to pick one
option: either make the result `Fn` (or `FnMut`) and require the inputs to be
`Fn` (or `FnMut`) closures, too; or accept any type of closure but return
`FnOnce`, which can only be called once.

```rust
>> comp(|y|{2*y}, |x|{1+x})(1)
4

>> fn id<T>(t: T) -> T { t }
>> comp(|y|{2*y}, id)(3)
6

>> fn compose<T: 'static>(v: Vec<Box<dyn FnOnce(T) -> T>>) -> Box<dyn FnOnce(T) -> T> { v.into_iter().rfold(Box::new(id), |acc, f| Box::new(comp(f, acc))) }
>> fn quadruple(n: i32) -> i32 { compose::<i32>(vec![Box::new(|y|{2*y}),Box::new(|y|{2*y})])(n) }
>> quadruple(3)
12
```

**Note:** Since Rust is a more low-level language than Haskell, more work is
required from a programmer to express their intent. A closure trait like
`FnOnce(T) -> T` is just an "interface". Every closure has its own anonymous
type which implements this trait, so closures of different types can not be put
into the same vector directly. This is why there is a need to put them into a
`Box` (a *trait object*, this is how "dynamic dispatch" is implemented in Rust). Potentially, `compose` can be
changed to take function pointers `fn(T) -> T`, however since the accumulating
function needs to return a closure, the return type of `compose` will still
remain a closure. Using uniform `Box` type both for input and output parameters
allows to use `compose` on its own results, which is a more uniform approach.

## 7.6 Binary string transmitter

`chapter7-functions.hs`
```haskell
import Data.Char

type Bit = Int

bin2intZ :: [Bit] -> Int
bin2intZ bits = sum [w*b | (w,b) <- zip weights bits]
                where weights = iterate (*2) 1

bin2intF :: [Bit] -> Int
bin2intF = foldr (\x y -> x + 2*y) 0

int2bin :: Int -> [Bit]
int2bin 0 = []
int2bin n = n `mod` 2 : int2bin (n `div` 2)

make8 :: [Bit] -> [Bit]
make8 bits = take 8 (bits ++ repeat 0)

encode :: String -> [Bit]
encode = concat . map (make8 . int2bin . ord)

chop8 :: [Bit] -> [[Bit]]
chop8 [] = []
chop8 bits = take 8 bits : chop8 (drop 8 bits)

decode :: [Bit] -> String
decode = map (chr . bin2intF) . chop8

transmit :: String -> String
transmit = decode . channel . encode

channel :: [Bit] -> [Bit]
channel = id
```

```haskell
λ> take 10 (iterate (*2) 1)
[1,2,4,8,16,32,64,128,256,512]
λ> bin2intZ [1,0,1,1]
13
λ> int2bin 13
[1,0,1,1]
λ> make8 (int2bin 13)
[1,0,1,1,0,0,0,0]
λ> encode "abc"
[1,0,0,0,0,1,1,0,0,1,0,0,0,1,1,0,1,1,0,0,0,1,1,0]
λ> chop8 (encode "abc")
[[1,0,0,0,0,1,1,0],[0,1,0,0,0,1,1,0],[1,1,0,0,0,1,1,0]]
λ> decode [1,0,0,0,0,1,1,0,0,1,0,0,0,1,1,0,1,1,0,0,0,1,1,0]
"abc"
λ> transmit "higher-order functions are easy"
"higher-order functions are easy"
```

```elisp
(defun iterate (f v n)
  (if (= n 0) nil
    (cons v (iterate f (funcall f v) (1- n)))))
(iterate '2* 1 8)
(1 2 4 8 16 32 64 128)

(defun bit2int/i (b)
  (apply '+ (mapcar* '* b (iterate '2* 1 (length b)))))
(bit2int/i '(1 0 1 1))
13

(defun bit2int/f (b)
  (foldr/r (lambda (x y) (+ x (2* y))) 0 b))
(bit2int/f '(1 0 1 1))
13

(defun int2bin (n)
  (if (= n 0) nil
    (cons (% n 2) (int2bin (/ n 2)))))
(int2bin 13)
(1 0 1 1)

(defun make8 (l)
  (seq-take (seq-concatenate 'list l (make-list 8 0)) 8))
(make8 (int2bin 13))
(1 0 1 1 0 0 0 0)

(defun encode (s)
  (apply 'seq-concatenate 'list
         (mapcar (lambda (c) (make8 (int2bin c))) s)))
(encode "abc")
(1 0 0 0 0 1 1 0 0 1 0 0 ...)

(defun chop8 (bits)
  (seq-partition bits 8))
(chop8 (encode "abc"))
((1 0 0 0 0 1 1 0) (0 1 0 0 0 1 1 0) (1 1 0 0 0 1 1 0))

(defun decode (bits)
  (concat (mapcar 'bit2int/f (chop8 bits))))
(decode '(1 0 0 0 0 1 1 0 0 1 0 0 0 1 1 0 1 1 0 0 0 1 1 0))
"abc"

(defalias 'channel 'id)

(defalias 'transmit (compose '(decode channel encode)))
(transmit "higher-order functions are easy")
"higher-order functions are easy"
```

```rust
>> std::iter::successors(Some(1), |x| Some(x * 2)).take(10).collect::<Vec<_>>()
[1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

>> fn bin2int_z(xs: Vec<i32>) -> i32 { xs.iter().zip(std::iter::successors(Some(1), |x| Some(x * 2))).map(|(x,y)| x*y).sum() }
>> bin2int_z(vec![1,0,1,1])
13

>> fn bin2int_f(xs: Vec<i32>) -> i32 { xs.iter().rfold(0, |acc,x| x+2*acc) }
>> bin2int_f(vec![1,0,1,1])
13

>> fn int2bin(n: i32) -> Vec<i32> { if n == 0 { vec![] } else { let mut v = vec![n % 2]; v.extend(int2bin(n / 2)); v } }
>> int2bin(13)
[1, 0, 1, 1]

>> fn make8(bits: Vec<i32>) -> Vec<i32> { bits.into_iter().chain(std::iter::repeat(0)).take(8).collect() }
>> make8(int2bin(13))
[1, 0, 1, 1, 0, 0, 0, 0]

>> fn encode(s: &str) -> Vec<i32> { s.chars().flat_map(|c| make8(int2bin(c as i32))).collect() }
>> encode("abc")
[1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0]

>> fn chop8(bits: Vec<i32>) -> Vec<Vec<i32>> { bits.chunks(8).map(<[i32]>::to_vec).collect() }
>> chop8(encode("abc"))
[[1, 0, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 0, 1, 1, 0], [1, 1, 0, 0, 0, 1, 1, 0]]

>> fn decode(bits: Vec<i32>) -> String { chop8(bits).into_iter().map(bin2int_f).filter_map(|i| char::from_u32(i as u32)).collect() }
>> decode(vec![1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0])
"abc"

>> fn channel<T>(t: T) -> T { id(t) }
>> fn transmit(s: &str) -> String { decode(channel(encode(s))) }
>> transmit("higher-order functions are not easy in Rust")
"higher-order functions are not easy in Rust"
```

**Note:** `filter_map` silently drops invalid character codes, while Haskell's
`chr` raises an error.

## 7.7 Voting algorithms

```haskell
import Data.List

votes :: [String]
votes = ["Red", "Blue", "Green", "Blue", "Blue", "Red"]

count :: Eq a => a -> [a] -> Int
count x = length . filter (== x)

rmdups :: Eq a => [a] -> [a]
rmdups [] = []
rmdups (x:xs) = x : filter (/= x) (rmdups xs)

result :: Ord a => [a] -> [(Int,a)]
result vs = sort [(count v vs, v) | v <- rmdups vs]

winner :: Ord a => [a] -> a
winner = snd . last . result

ballots :: [[String]]
ballots = [["Red", "Green"],
           ["Blue"],
           ["Green", "Red", "Blue"],
           ["Blue", "Green", "Red"],
           ["Green"]]

rmempty :: Eq a => [[a]] -> [[a]]
rmempty = filter (/= [])

elim :: Eq a => a -> [[a]] -> [[a]]
elim x = map (filter (/= x))

rank :: Ord a => [[a]] -> [a]
rank = map snd . result . map head

winner' :: Ord a => [[a]] -> a
winner' bs = case rank (rmempty bs) of
              [c] -> c
              (c:cs) -> winner' (elim c bs)

λ> count "Red" votes
2
λ> rmdups votes
["Red","Blue","Green"]
λ> result votes
[(1,"Green"),(2,"Red"),(3,"Blue")]
λ> winner votes
"Blue"

λ> elim "Red" ballots
[["Green"],["Blue"],["Green","Blue"],["Blue","Green"],["Green"]]
λ> rank ballots
["Red","Blue","Green"]
λ> winner' ballots
"Green"
```

```elisp
(setq votes '("Red" "Blue" "Green" "Blue" "Blue" "Red"))

(defun count/s (x l)
  (seq-count (lambda (s) (string= s x)) l))
(count/s "Red" votes)
2

(defun rmdups (l)
  (pcase l
    ('() ())
    (`(,x . ,xs) (cons x
                       (seq-filter (lambda (s) (not (string= s x)))
                                   (rmdups xs))))))
(rmdups votes)
("Red" "Blue" "Green")

(defun result (vs)
  (seq-sort (lambda (l r) (< (car l) (car r)))
            (seq-map (lambda (v) (cons (count/s v vs) v)) (rmdups vs))))
(result votes)
((1 . "Green") (2 . "Red") (3 . "Blue"))

(defalias 'winner (compose '(cdar last result)))
(winner votes)
"Blue"

(setq ballots '(("Red" "Green")
           ("Blue")
           ("Green" "Red" "Blue")
           ("Blue" "Green" "Red")
           ("Green")))

(defun rmempty (ll) (seq-remove 'not ll))

(defun elim (x ll)
  (seq-map (lambda (l) (seq-filter (lambda (s) (not (string= s x))) l)) ll))
(elim "Red" ballots)
(("Green") ("Blue") ("Green" "Blue") ("Blue" "Green") ("Green"))

(defun rank (ll)
    (seq-map 'cdr (result (seq-map 'car ll))))
(rank ballots)
("Red" "Blue" "Green")

(defun winner/b (bs)
  (pcase (rank (rmempty bs))
    (`(,c . nil) c)
    (`(,c . ,cs) (winner/b (elim c bs)))))
(winner/b ballots)
"Green"
```

```rust
>> let votes = vec!["Red", "Blue", "Green", "Blue", "Blue", "Red"];
>> fn count<T: PartialEq>(x: &T, v: &[T]) -> usize { v.iter().filter(|e| *e == x).count() }
>> count(&"Red", &votes)
2
```

**Note:** Need to borrow "Red" to make `x` argument of type `&&str` to match the
type `v` of `&[&str]`.

```rust
>> fn rmdups<T: PartialEq + Clone>(v: &[T]) -> Vec<T> { match v { [] => vec![], [x, xs @ ..] => [vec![x.clone()], rmdups(xs).into_iter().filter(|e| e != x).collect()].concat() } }
>> rmdups(&votes)
["Red", "Blue", "Green"]

>> fn rmdups_f<T: PartialEq + Clone>(v: &[T]) -> Vec<T> { let mut res = Vec::new(); for x in v { if !res.contains(x) { res.push(x.clone()); } } res }
>> rmdups_f(&votes)
["Red", "Blue", "Green"]

>> fn result<T: Ord + Clone>(vs: &[T]) -> Vec<(usize,T)> { let mut s: Vec<_> = rmdups(vs).into_iter().map(|v| (count(&v, vs), v)).collect(); s.sort(); s }
>> result(&votes)
[(1, "Green"), (2, "Red"), (3, "Blue")]

>> fn winner<T: Ord + Clone>(vs: &[T]) -> T { result(vs).pop().unwrap().1 }
>> winner(&votes)
"Blue"

>> let ballots = vec![vec!["Red", "Green"], vec!["Blue"], vec!["Green", "Red", "Blue"], vec!["Blue", "Green", "Red"], vec!["Green"]];
```

**Note:** For fixed size array-of-arrays every element needs to have the same
size. Because of that we need to use either vectors or arrays of slices.

```rust
>> fn rmempty<T: Clone>(vs: &[Vec<T>]) -> Vec<Vec<T>> { vs.iter().filter(|v| !v.is_empty()).cloned().collect() }
```

**Note:** It would be nice to use `vs: &[&[T]]` but then we can not pass
`ballots` into it because it is defined as vector of vectors, thus `&ballots`
has type `&Vec<Vec<T>>`, which auto-derefs to `&[Vec<T>]`, not `&[&[T]]`.
A function generic over the element type, `fn f<T, V: AsRef<[T]>>(vs: &[V])`,
accepts both `&[Vec<T>]` and `&[&[T]]`.

```rust
>> fn elim<T: PartialEq + Clone>(x: &T, vs: &[Vec<T>]) -> Vec<Vec<T>> { vs.iter().map(|v| v.iter().filter(|e| *e != x).cloned().collect()).collect() }
>> elim(&"Red", &ballots)
[["Green"], ["Blue"], ["Green", "Blue"], ["Blue", "Green"], ["Green"]]

>> fn rank<T: Ord + Clone>(vs: &[Vec<T>]) -> Vec<T> { result(&vs.iter().map(|v| v[0].clone()).collect::<Vec<T>>()).into_iter().map(|(_, c)| c).collect() }
>> rank(&ballots)
["Red", "Blue", "Green"]

>> fn winner_b<T: Ord + Clone>(bs: &[Vec<T>]) -> T { match rank(&rmempty(bs)).as_slice() { [] => panic!(), [c] => c.clone(), [c, ..] => winner_b(&elim(c, bs)) } }
>> winner_b(&ballots)
"Green"
```

**Note:** Rust requires `match` to be exhaustive, so `winner_b` has to handle
the empty list. The `case` in Haskell's `winner'` silently omits it, and would
fail at run time.

## 7.9 Exercises

```haskell
listcomp :: (a -> b) -> (a -> Bool) -> [a] -> [b]
listcomp f p xs = map f (filter p xs)

listcomp2 :: (a -> b) -> (a -> Bool) -> [a] -> [b]
listcomp2 f p = map f . filter p

λ> listcomp2 ord (== 'a') ['a', 'b', 'c', 'a']
[97,97]

allM :: (a -> Bool) -> [a] -> Bool
allM p xs = and (map p xs)

allM2 :: (a -> Bool) -> [a] -> Bool
allM2 p = and . map p

anyM :: (a -> Bool) -> [a] -> Bool
anyM p xs = or (map p xs)

anyM2 :: (a -> Bool) -> [a] -> Bool
anyM2 p = or . map p

takeWhileR :: (a -> Bool) -> [a] -> [a]
takeWhileR _ []                 = []
takeWhileR p (x:xs) | p x       = x : takeWhileR p xs
                    | otherwise = []

dropWhileR :: (a -> Bool) -> [a] -> [a]
dropWhileR _ [] = []
dropWhileR p (x:xs) | p x       = dropWhileR p xs
                    | otherwise = x : xs

mapF :: (a -> b) -> [a] -> [b]
mapF f = foldr cf []
          where cf x xs = f x : xs

mapFL :: (a -> b) -> [a] -> [b]
mapFL f = foldr (\x xs -> f x : xs) []

filterF :: (a -> Bool) -> [a] -> [a]
filterF p = foldr cp []
             where cp x xs | p x       = x : xs
                           | otherwise = xs

filterFL :: (a -> Bool) -> [a] -> [a]
filterFL p = foldr (\x xs -> if p x then x : xs else xs) []

dec2int :: [Int] -> Int
dec2int = foldl (\x y -> 10*x + y) 0

λ> dec2int [2,3,4,5]
2345

myCurry :: ((a,b) -> c) -> (a -> b -> c)
myCurry f = \x -> (\y -> f (x,y))

myCurry2 :: ((a,b) -> c) -> (a -> b -> c)
myCurry2 f = \x y -> f (x,y)

plus :: Num a => (a,a) -> a
plus (x,y) = x + y

λ> plus (2,3)
5
λ> myCurry plus 2 3
5

myUncurry :: (a -> b -> c) -> ((a,b) -> c)
myUncurry f = \(x,y) -> f x y

λ> myUncurry add (2,3)
5

unfold :: (a -> Bool) -> (a -> b) -> (a -> a) -> a -> [b]
unfold p h t x | p x       = []
               | otherwise = h x : unfold p h t (t x)

int2binU :: Int -> [Bit]
int2binU = unfold (== 0) (`mod` 2) (`div` 2)

chop8U :: [Bit] -> [[Bit]]
chop8U = unfold null (take 8) (drop 8)

iterateU :: (a -> a) -> a -> [a]
iterateU f = unfold (const False) id f

mapU :: (a -> b) -> [a] -> [b]
mapU f = unfold null (f . head) tail

addParity :: [Bit] -> [Bit]
addParity bits = bits ++ [(count 1 bits) `mod` 2]
λ> addParity [1,0,1]
[1,0,1,0]
λ> addParity [1,1,1]
[1,1,1,1]

encodeP :: String -> [Bit]
encodeP = concat . map (addParity . make8 . int2bin . ord)
λ> encodeP "abc"
[1,0,0,0,0,1,1,0,1,0,1,0,0,0,1,1,0,1,1,1,0,0,0,1,1,0,0]

chopN :: Int -> [Bit] -> [[Bit]]
chopN _ [] = []
chopN n bits = take n bits : chopN n (drop n bits)

chop9 = chopN 9

removeParity :: [Bit] -> [Bit]
removeParity bits = if addParity bits' == bits then bits' else error "Parity error"
                    where bits' = init bits
λ> removeParity [1,0,1,0]
[1,0,1]
λ> removeParity [1,0,1,1]
Main: Parity error

decodeP :: [Bit] -> String
decodeP = map (chr . bin2intF . removeParity) . chop9

faultyChannel = tail

λ> (decodeP . channel . encodeP) "abc"
"abc"
λ> (decodeP . faultyChannel . encodeP) "abc"
Main: Parity error

interleave :: a -> a -> [a]
interleave x y = [x, y] ++ interleave x y

altMap :: (a -> b) -> (a -> b) -> [a] -> [b]
altMap f g = zipWith ($) (interleave f g)

λ> altMap (+10) (+100) [0,1,2,3,4]
[10,101,12,103,14]
```

**Note:** The symbol `$` denotes "function application operator": `f $ x = f x`.

```haskell
luhnDouble :: Int -> Int
luhnDouble n = if 2 * n > 9 then 2 * n - 9 else 2 * n

luhn :: [Int] -> Bool
luhn ns = sum (altMap luhnDouble id ns) `mod` 10 == 0

λ> luhn [1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4]
True

int2dec :: Int -> [Int]
int2dec n = reverse (unfold (== 0) (`mod` 10) (`div` 10) n)

λ> int2dec 1111222233334444
[1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4]
λ> luhn (int2dec 1111222233334444)
True
```

```elisp
(defun listcomp (f p xs)
  (seq-map f (seq-filter p xs)))
(listcomp '2* (lambda (x) (eq ?a x)) "abca")
(194 194)

(defun listcomp/2 (f p)
  (compose (list (apply-partially 'seq-map f)
                 (apply-partially 'seq-filter p))))
(funcall (listcomp/2 '2* (lambda (x) (eq ?a x))) "abca")
(194 194)

(defun all/m (p xs)
  (eval (cons 'and (seq-map p xs))))
(all/m 'even '(2 4 6 8))
t

(defun any/m (p xs)
  (eval (cons 'or (seq-map p xs))))
(any/m 'odd '(2 4 6 8))
nil
```

**Note:** Use of `eval` is a way to apply the special forms `and`, `or` to
a list of arguments. The call to `cons` creates a cons cell for the
function call expression.

```elisp
(defun all/m (p xs)
  (eval (cons 'and (seq-map p xs))))
(all/m 'even '(2 4 6 8))
t

(defun any/m (p xs)
  (eval (cons 'or (seq-map p xs))))
(any/m 'odd '(2 4 6 8))
nil

(defun take-while (p l)
  (pcase l
    ('() '())
    (`(,x . ,xs) (if (funcall p x) (cons x (take-while p xs)) '()))))
(take-while 'even '(2 4 6 7 8))
(2 4 6)

(defun drop-while (p l)
  (pcase l
    ('() '())
    (`(,x . ,xs) (if (funcall p x) (drop-while p xs) l))))
(drop-while 'odd '(1 3 5 6 7))
(6 7)

(defun map/fl (f l)
  (foldr/r (lambda (x xs) (cons (funcall f x) xs)) '() l))
(map/fl '1+ '(1 2 3 4 5))
(2 3 4 5 6)

(defun filter/fl (p l)
  (foldr/r (lambda (x xs) (if (funcall p x) (cons x xs) xs)) '() l))
(filter/fl 'odd '(1 2 3 4 5))
(1 3 5)

(defun dec2int (d)
  (foldl/r (lambda (x y) (+ (* 10 x) y)) 0 d))
(dec2int '(2 3 4 5))
2345

(defun curry (f)
  (lambda (x) (lambda (y) (funcall f x y))))
(funcall (funcall (curry #'+) 2) 3)
5

(defun uncurry (f)
  (lambda (x y) (funcall (funcall f x) y)))
(funcall (uncurry (curry #'+)) 2 3)
5

(defun unfold (p h t x)
  (if (funcall p x) '()
    (cons (funcall h x) (unfold p h t (funcall t x)))))

(defalias 'int2bin/u (apply-partially 'unfold 'zerop
                             (lambda (x) (mod x 2))
                             (lambda (x) (/ x 2))))
(int2bin/u 13)
(1 0 1 1)

(defalias 'chop8/u (apply-partially 'unfold 'null
                                    (apply-partially 'take 8)
                                    (apply-partially 'nthcdr 8)))
(chop8/u (encode "abc"))
((1 0 0 0 0 1 1 0) (0 1 0 0 0 1 1 0) (1 1 0 0 0 1 1 0))
```

**Note:** Did not implement `iterate/u` because it assumes "lazy" evaluation.

```elisp
(defun map/u (f x) (unfold 'null
                           (lambda (x) (funcall f (car x)))
                           'cdr x))
(map/u #'1+ '(1 2 3 4 5))
(2 3 4 5 6)

(defun add-parity (bits)
  (append bits (list (% (seq-count (apply-partially '= 1) bits) 2))))
(add-parity '(1 0 1))
(1 0 1 0)
(add-parity '(1 1 1))
(1 1 1 1)

(defun encode/p (s)
  (apply 'seq-concatenate 'list
         (mapcar (lambda (c) (add-parity (make8 (int2bin c)))) s)))
(encode/p "abc")
(1 0 0 0 0 1 1 0 1 0 1 0 ...)

(defun chop9 (bits)
  (seq-partition bits 9))

(defun remove-parity (bits)
  (let ((raw-bits (take (1- (length bits)) bits)))
    (if (equal (add-parity raw-bits) bits) raw-bits
      (error "Parity error"))))
(remove-parity '(1 0 1 0))
(1 0 1)
(remove-parity '(1 0 1 1))
Debugger entered--Lisp error: (error "Parity error")

(defun decode/p (bits)
  (concat (mapcar (lambda (ch) (bit2int/f (remove-parity ch))) (chop9 bits))))
(decode/p (encode/p "abc"))

(defalias 'faulty-channel #'cdr)

(funcall (compose '(decode/p channel encode/p)) "abc")
"abc"
(funcall (compose '(decode/p faulty-channel encode/p)) "abc")
Debugger entered--Lisp error: (error "Parity error")

(defun altmap (f g l)
  (pcase l
    ('() '())
    (`(,x . ,xs) (cons (funcall f x) (altmap g f xs)))))
(altmap (apply-partially #'+ 10) (apply-partially #'+ 100) '(0 1 2 3 4))
(10 101 12 103 14)

(defun luhnDouble (n)
  (if (> (* 2 n) 9) (- (* 2 n) 9) (* 2 n)))

(require 'dash)

(defun luhn (ns)
  (= (mod (-sum (altmap 'luhnDouble 'id ns)) 10) 0))
(luhn '(1 1 1 1 2 2 2 2 3 3 3 3 4 4 4 4))
t

(defun int2dec (n)
  (nreverse (unfold 'zerop (lambda (x) (mod x 10)) (lambda (x) (/ x 10)) n)))
(int2dec 1111222233334444)
(1 1 1 1 2 2 2 2 3 3 3 3 ...)
(luhn (int2dec 1111222233334444))
t
```

```rust
>> fn listcomp<F, P, T, S>(f: F, p: P, xs: &[T]) -> Vec<S> where F: Fn(&T)->S, P: Fn(&T)->bool { xs.iter().filter(|x| p(x)).map(f).collect() }
>> listcomp(|c| *c as i32, |c| *c == 'a', &['a','b','c','a'])
[97, 97]
```

**Note:** `f` can be passed to `map` directly, but `p` can not be passed to
`filter` directly because the filtering function receives an element of type
`&&T`: `iter()` yields `&T` and `filter` expects that the predicates take a
reference again. Unlike C++, in Rust multiple references do not collapse, instead they
behave more like the "pointer" types from C++ because references also track the
depth of borrowing.

```rust
>> fn all_m<P, T>(p: P, xs: &[T]) -> bool where P: Fn(&T)->bool { xs.iter().map(p).rfold(true, |acc,x| acc && x) }
>> all_m(even, &[2, 4, 6, 8])
true
```

**Note:** Unlike the standard `all`, our implementation is not "lazy".

```rust
>> fn any_m<P, T>(p: P, xs: &[T]) -> bool where P: Fn(&T)->bool { xs.iter().map(p).rfold(false, |acc,x| acc || x) }
>> any_m(odd, &[2, 4, 6, 8])
false

>> fn take_while_r<P, T: Clone>(p: P, xs: &[T]) -> Vec<T> where P: Fn(&T)->bool { match xs { [x, xs @ ..] if p(x) => [vec![x.clone()], take_while_r(p, xs)].concat(), _ => vec![] } }
>> take_while_r(even, &[2,4,6,7,8])
[2, 4, 6]

>> fn drop_while_r<P, T>(p: P, xs: &[T]) -> &[T] where P: Fn(&T)->bool { match xs { [x, rest @ ..] if p(x) => drop_while_r(p, rest), _ => xs } }
>> drop_while_r(odd, &[1,3,5,6,7])
[6, 7]

>> fn map_f<F,T,S>(f: F, xs: &[T]) -> Vec<S> where F: Fn(&T)->S { xs.iter().rfold(vec![], |mut acc,x| { acc.insert(0, f(x)); acc }) }
>> map_f(|x| 1+x, &[1,2,3,4,5])
[2, 3, 4, 5, 6]

>> fn filter_f<P,T:Clone>(p: P, xs: &[T]) -> Vec<T> where P: Fn(&T)->bool { xs.iter().rfold(vec![], |mut acc,x| { if p(x) { acc.insert(0, x.clone()); } acc }) }
>> filter_f(odd, &[1,2,3,4,5])
[1, 3, 5]

>> fn dec2int(n: &[i32]) -> i32 { n.iter().fold(0, |acc, x| acc*10+x) }
>> dec2int(&[2,3,4,5])
2345

>> fn curry<F, A, B, C>(f: F) -> impl Fn(A) -> Box<dyn Fn(B) -> C> where F: Fn(A, B) -> C + Copy + 'static, A: Copy + 'static, B: 'static, C: 'static { move |x| Box::new(move |y| f(x, y)) }
>> { let plus=|a,b| a+b; curry(plus)(2)(3) }
5
```

**Note:** It is not allowed to specify `impl Fn(A) -> impl Fn(B) -> C` as the
return type for `curry` because Rust does not allow nested `impl` trait
types. Thus, we have to return the inner closure as a trait object (*boxed
closure*). A `Box<dyn ...>` type implicitly requires its contents to live for the
whole program (`'static`), so all type parameters need this bound. `F` and `A`
also need `Copy` because the outer closure can be called many times, and each
call moves copies of `f` and `x` into a new inner closure.

```rust
>> fn uncurry<F,G,A,B,C>(f: F) -> impl Fn(A, B) -> C where F: Fn(A) -> G, G: Fn(B) -> C { move |x,y| f(x)(y) }
>> { let plus=|a,b| a+b; uncurry(curry(plus))(2, 3) }
5

>> fn unfold<P,H,T,A,B>(p: P, h: H, t: T, x: A) -> Vec<B> where P: Fn(&A)->bool, H: Fn(&A)->B, T: Fn(A)->A { if p(&x) { vec![] } else { let mut r = vec![h(&x)]; let tx = t(x); r.extend(unfold(p, h, t, tx)); r } }
```

**Note:** In `unfold`, we could not write the recursive call as `unfold(p, h, t,
t(x))` because while creating arguments to this call, the function objects are
*moved*, and this makes it impossible to use `t` for evaluating `t(x)`. This is
why we evaluate it before making the recursive call. An alternative would be to
pass `t` by reference: `t: &T`, but this is not aligned with `p` and `h`.

```rust
>> fn int2bin_u(n: i32) -> Vec<i32> { unfold(|x| *x == 0, |x| x % 2, |x| x / 2, n) }
>> int2bin_u(13)
[1, 0, 1, 1]
>> fn chop8_u(bits: Vec<i32>) -> Vec<Vec<i32>> { unfold(|v| v.is_empty(), |v| v[..8].to_vec(), |mut v| v.split_off(8), bits) }
>> chop8_u(encode("abc"))
[[1, 0, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 0, 1, 1, 0], [1, 1, 0, 0, 0, 1, 1, 0]]

>> fn unfold_u<A, B>(p: impl Fn(&A) -> bool, h: impl Fn(&A) -> B, t: impl Fn(&A) -> A, x: A) -> impl Iterator<Item = B> { std::iter::successors(Some(x), move |x| Some(t(x))).take_while(move |x| !p(x)).map(move |x| h(&x)) }
>> fn iterate_u<A: Clone>(f: impl Fn(&A) -> A, x: A) -> impl Iterator<Item = A> { unfold_u(|_| false, |x: &A| x.clone(), f, x) }
>> iterate_u(|x| x * 2, 1).take(10).collect::<Vec<_>>()
[1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
```

**Note:** In order to implement `iterate_u` which assumes "lazy" evaluation we
need to use iterators.

```rust
>> fn map_u<F,T,S>(f: F, xs: &[T]) -> Vec<S> where F: Fn(&T)->S { unfold(|v| v.is_empty(), |v| f(&v[0]), |v| &v[1..], xs) }
>> map_u(|x| 1+x, &[1,2,3,4,5])
[2, 3, 4, 5, 6]

>> fn add_parity(mut bits: Vec<i32>) -> Vec<i32> { bits.push(count(&1, &bits) as i32 % 2); bits }
>> add_parity(vec![1,0,1])
[1, 0, 1, 0]
>> add_parity(vec![1,1,1])
[1, 1, 1, 1]

>> fn encode_p(s: &str) -> Vec<i32> { s.chars().flat_map(|c| add_parity(make8(int2bin(c as i32)))).collect() }
>> encode_p("abc")
[1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0]

>> fn chop_n(n: usize, bits: Vec<i32>) -> Vec<Vec<i32>> { bits.chunks(n).map(<[i32]>::to_vec).collect() }
>> fn chop9(bits: Vec<i32>) -> Vec<Vec<i32>> { chop_n(9, bits) }
```

**Note:** `chop_n` handles correctly the case when the length of the input vector
is not a multiple of `n`.

```rust
>> fn init<T>(xs: &[T]) -> &[T] { &xs[..xs.len()-1] }

>> fn remove_parity(bits: Vec<i32>) -> Vec<i32> { let bits_i = init(&bits).to_vec(); if add_parity(bits_i.clone()) == bits { bits_i } else { panic!("Parity error") } }
>> remove_parity(vec![1,0,1,0])
[1, 0, 1]
>> remove_parity(vec![1,1,1,1])
[1, 1, 1]
>> remove_parity(vec![1,1,1,0])
thread '<unnamed>' panicked at src/lib.rs:...:
Parity error
```

```rust
>> fn decode_p(bits: Vec<i32>) -> String { chop9(bits).into_iter().map(|b| bin2int_f(remove_parity(b))).filter_map(|i| char::from_u32(i as u32)).collect() }

>> fn faulty_channel(bits: Vec<i32>) -> Vec<i32> { bits[1..].to_vec() }
>> faulty_channel(vec![0,1,0,1])
[1, 0, 1]

>> fn transmit_p(s: &str) -> String { decode_p(channel(encode_p(s))) }
>> transmit_p("test")
"test"
>> fn transmit_f(s: &str) -> String { decode_p(faulty_channel(encode_p(s))) }
>> transmit_f("test")
thread '<unnamed>' panicked at src/lib.rs:...:
Parity error

>> fn alt_map<F,G,T,S>(f: F, g: G, xs: &[T]) -> Vec<S> where F: Fn(&T)->S, G: Fn(&T)->S { [&f as &dyn Fn(&T) -> S, &g].into_iter().cycle().zip(xs).map(|(h, x)| h(x)).collect() }
>> alt_map(|x| 10+x, |x| 100+x, &[0,1,2,3,4])
[10, 101, 12, 103, 14]
>> fn luhn_double(n: i32) -> i32 { if 2*n > 9 { 2*n-9 } else { 2*n } }
>> fn luhn(ns: &[i32]) -> bool { alt_map(|x| luhn_double(*x), |x| *x, ns).iter().sum::<i32>() % 10 == 0 }
>> luhn(&[1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4])
true
```

```rust
>> fn int2dec(n: i64) -> Vec<i32> { let mut v = unfold(|x| *x == 0, |x| (x % 10) as i32, |x| x / 10, n); v.reverse(); v }
>> int2dec(1111222233334444)
[1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
>> luhn(&int2dec(1111222233334444))
true
```
