! scikit-learn 1.6.1 utils/_chunking.py, under the retained sklearn BSD license.
! Owned arrays and one-based inclusive sections are native Fortran adaptations.
module sklearn_batches
  use sklearn_common, only: require
  implicit none
  private
  public :: index_slice, gen_batches, gen_even_slices

  type :: index_slice
    integer :: first = 1
    integer :: last = 0
  end type
contains
  function gen_batches(n,batch_size,min_batch_size) result(slices)
    integer, intent(in) :: n,batch_size
    integer, intent(in), optional :: min_batch_size
    type(index_slice), allocatable :: slices(:)
    integer :: minimum,full,remainder,i,start
    call require(n>=1,'gen_batches requires n >= 1')
    call require(batch_size>=1,'gen_batches requires batch_size >= 1')
    minimum=0
    if(present(min_batch_size)) minimum=min_batch_size
    call require(minimum>=0,'gen_batches requires min_batch_size >= 0')
    ! Count accepted full batches without overflowing end + minimum. Once the
    ! source loop skips a batch its start never advances again.
    full=0
    if(minimum<=n) full=min(n/batch_size,(n-minimum)/batch_size)
    remainder=0
    if(full*batch_size<n) remainder=1
    allocate(slices(full+remainder))
    start=0
    do i=1,full
      slices(i)%first=start+1
      start=start+batch_size
      slices(i)%last=start
    enddo
    if(remainder==1) slices(full+1)=index_slice(start+1,n)
  end function

  function gen_even_slices(n,n_packs,n_samples) result(slices)
    integer, intent(in) :: n,n_packs
    integer, intent(in), optional :: n_samples
    type(index_slice), allocatable :: slices(:)
    integer :: packs,base,extra,i,width,start,finish
    call require(n>=1,'gen_even_slices requires n >= 1')
    call require(n_packs>=1,'gen_even_slices requires n_packs >= 1')
    if(present(n_samples)) call require(n_samples>=1,'gen_even_slices requires n_samples >= 1')
    packs=min(n,n_packs)
    allocate(slices(packs))
    base=n/n_packs;extra=mod(n,n_packs);start=0
    do i=1,packs
      width=base
      if(i<=extra) width=width+1
      finish=start+width
      if(present(n_samples)) finish=min(n_samples,finish)
      ! Retain even empty slices after clipping, as the Python generator does.
      slices(i)=index_slice(start+1,finish)
      start=finish
    enddo
  end function
end module
