program test_batches
  use sklearn_batches,only:index_slice,gen_batches,gen_even_slices
  use sklearn_common,only:require
  implicit none
  type(index_slice),allocatable :: s(:)
  integer :: h
  s=gen_batches(7,3,min_batch_size=2)
  call require(size(s)==2,'merge short final batch')
  call require(all(s%first==[1,4]).and.all(s%last==[3,7]),'merged sections')
  s=gen_batches(7,3,min_batch_size=8)
  call require(size(s)==1.and.s(1)%last==7,'minimum larger than data')
  s=gen_even_slices(10,3)
  call require(all(s%first==[1,5,8]).and.all(s%last==[4,7,10]),'balanced sections')
  s=gen_even_slices(10,3,n_samples=2)
  call require(all(s%first==[1,3,3]).and.all(s%last==[2,2,2]),'retain clipped empty sections')
  s=gen_even_slices(2,7)
  call require(size(s)==2.and.all(s%last==[1,2]),'skip zero-width packs')
  h=huge(0)
  s=gen_batches(h,h,min_batch_size=h)
  call require(size(s)==1.and.s(1)%last==h,'batch overflow avoidance')
  s=gen_even_slices(h,2)
  call require(s(1)%last==h/2+1.and.s(2)%last==h,'balanced integer boundary')
  print *,'batch slices native passed'
end program
