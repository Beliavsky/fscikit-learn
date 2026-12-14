! weighted_mode: sklearn 1.6.1 utils/extmath.py (BSD-3-Clause).
! See THIRD_PARTY_NOTICES.md and LICENSES/scikit-learn-COPYING.
! Native rank/storage adapters and integer grouping are MIT contributions.
module sklearn_extmath
  use sklearn_common,only:dp,require
  use sklearn_label_encoding,only:real_label_encoder
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use sklearn_ieee_math,only:ieee_difference
  use sklearn_randomized_range,only:randomized_range_finder
  use sklearn_randomized_svd,only:randomized_svd,randomized_svd_result
  use sklearn_randomized_eigsh,only:randomized_eigsh,randomized_eigsh_result
  use sklearn_sparse_dot,only:safe_sparse_dot
  use sklearn_numeric_extmath,only:row_norms,squared_norm,softmax,softmax_inplace
  use sklearn_numeric_extmath,only:svd_flip,density
  use sklearn_cumulative,only:stable_cumsum
  use sklearn_determinant,only:fast_logdet
  use sklearn_nonnegative,only:make_nonnegative
  use sklearn_safe_square,only:safe_sqr,safe_sqr_inplace
  use sklearn_cartesian,only:cartesian,cartesian_axis,cartesian_into
  use,intrinsic::iso_fortran_env,only:int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_value,ieee_quiet_nan
  implicit none
  private
  public::weighted_mode,weighted_mode_result,randomized_range_finder
  public::randomized_svd,randomized_svd_result
  public::randomized_eigsh,randomized_eigsh_result
  public::safe_sparse_dot
  public::row_norms,squared_norm,softmax,softmax_inplace
  public::svd_flip,density
  public::stable_cumsum
  public::fast_logdet
  public::make_nonnegative
  public::safe_sqr,safe_sqr_inplace
  public::cartesian,cartesian_axis,cartesian_into
  type::weighted_mode_result
    real(dp),allocatable::values(:,:),counts(:,:)
  end type
contains
  impure elemental real(dp) function numeric_value(value) result(number)
    class(*),intent(in)::value
    select type(value)
    type is(real(dp));number=value
    type is(real(real32));number=real(value,dp)
    type is(integer);number=real(value,dp)
    type is(integer(int64));number=real(value,dp)
    type is(logical);number=real(merge(1,0,value),dp)
    class default
      call require(.false.,'weighted_mode requires real, integer or logical numeric data');number=0
    end select
  end function
  subroutine real_groups(a,ids,scores)
    real(dp),intent(in)::a(:,:)
    integer,allocatable,intent(out)::ids(:,:)
    real(dp),allocatable,intent(out)::scores(:)
    type(real_label_encoder)::encoder
    real(dp),allocatable::flat(:)
    flat=reshape(a,[size(a)]);call encoder%fit(flat)
    ids=reshape(encoder%transform(flat)+1,shape(a));scores=encoder%classes_
    where(ieee_is_nan(a))ids=0
  end subroutine
  subroutine integer_groups(a,ids,scores)
    integer(int64),intent(in)::a(:,:)
    integer,allocatable,intent(out)::ids(:,:)
    real(dp),allocatable,intent(out)::scores(:)
    integer(int64),allocatable::values(:),work(:)
    integer::n,width,start,mid,last,left,right,k,i,j,count,lo,hi
    values=reshape(a,[size(a)]);n=size(values);allocate(work(n));width=1
    do while(width<n)
      start=1
      do while(start<=n)
        mid=start+min(width,n-start+1)-1;last=mid+min(width,n-mid);left=start;right=mid+1
        do k=start,last
          if(left>mid)then
            work(k)=values(right);right=right+1
          else if(right>last)then
            work(k)=values(left);left=left+1
          else if(values(right)<values(left))then
            work(k)=values(right);right=right+1
          else
            work(k)=values(left);left=left+1
          end if
        end do
        start=last+1
      end do
      values=work
      if(width>n/2)exit
      width=2*width
    end do
    count=1
    do i=2,n
      if(values(i)==values(count))cycle
      count=count+1;values(count)=values(i)
    end do
    scores=real(values(:count),dp);allocate(ids(size(a,1),size(a,2)))
    do j=1,size(a,2)
      do i=1,size(a,1)
        lo=1;hi=count
        do while(lo<hi)
          mid=lo+(hi-lo)/2
          if(values(mid)<a(i,j))then
            lo=mid+1
          else
            hi=mid
          end if
        end do
        ids(i,j)=lo
      end do
    end do
  end subroutine
  subroutine encode_labels(a,ids,scores,input_rank)
    class(*),intent(in)::a(..)
    integer,allocatable,intent(out)::ids(:,:)
    real(dp),allocatable,intent(out)::scores(:)
    integer,intent(out)::input_rank
    integer::n,p
    input_rank=rank(a)
    call require(size(a,kind=int64)>0,'weighted_mode input must be nonempty')
    call require(size(a,kind=int64)<=huge(0),'weighted_mode input exceeds native array range')
    select rank(a)
    rank(0)
      select type(a)
      type is(integer);call integer_groups(reshape([int(a,int64)],[1,1]),ids,scores)
      type is(integer(int64));call integer_groups(reshape([a],[1,1]),ids,scores)
      type is(logical);call integer_groups(reshape([int(merge(1,0,a),int64)],[1,1]),ids,scores)
      class default;call real_groups(reshape([numeric_value(a)],[1,1]),ids,scores)
      end select
    rank(1)
      n=size(a)
      select type(a)
      type is(integer);call integer_groups(reshape(int(a,int64),[n,1]),ids,scores)
      type is(integer(int64));call integer_groups(reshape(a,[n,1]),ids,scores)
      type is(logical);call integer_groups(reshape(int(merge(1,0,a),int64),[n,1]),ids,scores)
      class default;call real_groups(reshape(numeric_value(a),[n,1]),ids,scores)
      end select
    rank(2)
      n=size(a,1);p=size(a,2)
      select type(a)
      type is(integer);call integer_groups(int(a,int64),ids,scores)
      type is(integer(int64));call integer_groups(a,ids,scores)
      type is(logical);call integer_groups(int(merge(1,0,a),int64),ids,scores)
      class default;call real_groups(numeric_value(a),ids,scores)
      end select
    rank default
      call require(.false.,'weighted_mode input rank must be zero, one or two')
    end select
  end subroutine
  function broadcast_weights(w,n,p,input_rank,flatten) result(weights)
    class(*),intent(in)::w(..)
    integer,intent(in)::n,p,input_rank
    logical,intent(in)::flatten
    real(dp),allocatable::weights(:,:),flat(:)
    integer::wr,wn,wp,i,j,k
    call require(size(w,kind=int64)<=huge(0),'weighted_mode weights exceed native array range')
    wr=rank(w);wn=1;wp=1
    select rank(w)
    rank(0);flat=[numeric_value(w)]
    rank(1);wp=size(w);flat=numeric_value(w)
    rank(2)
      wn=size(w,1);wp=size(w,2);allocate(flat(wn*wp));k=0
      do i=1,wn
        do j=1,wp
          k=k+1;flat(k)=numeric_value(w(i,j))
        end do
      end do
    rank default
      call require(.false.,'weighted_mode weight rank must be zero, one or two')
    end select
    allocate(weights(n,p))
    if(flatten)then
      call require(size(flat)==1.or.size(flat)==n*p,'weighted_mode flattened weight shape mismatch')
      k=0
      do i=1,n
        do j=1,p
          k=k+1;weights(i,j)=flat(merge(1,k,size(flat)==1))
        end do
      end do
    else if(input_rank==1)then
      call require(wr<=1.or.wn==1,'weighted_mode vector weight rank mismatch')
      call require(size(flat)==1.or.size(flat)==n,'weighted_mode vector weight shape mismatch')
      do i=1,n
        weights(i,1)=flat(merge(1,i,size(flat)==1))
      end do
    else
      call require((wn==1.or.wn==n).and.(wp==1.or.wp==p),'weighted_mode matrix weight shape mismatch')
      do i=1,n
        do j=1,p
          weights(i,j)=flat((merge(1,i,wn==1)-1)*wp+merge(1,j,wp==1))
        end do
      end do
    end if
  end function
  subroutine update_mode(value,count,score,total)
    real(dp),intent(inout)::value,count
    real(dp),intent(in)::score,total
    if(ieee_is_nan(total).or.ieee_is_nan(count))then
      count=ieee_value(0._dp,ieee_quiet_nan);return
    end if
    if(total>count)value=score
    count=max(total,count)
    if(count==0)count=0._dp
  end subroutine
  function weighted_mode(a,w,axis,flatten) result(result)
    class(*),intent(in)::a(..),w(..)
    integer,optional,intent(in)::axis
    logical,optional,intent(in)::flatten
    type(weighted_mode_result)::result
    integer,allocatable::ids(:,:)
    real(dp),allocatable::scores(:),weights(:,:),terms(:)
    real(dp)::total
    integer::input_rank,dim,n,p,c,i,j,k
    logical::all_values
    all_values=.false.;if(present(flatten))all_values=flatten
    call require(.not.(all_values.and.present(axis)),'weighted_mode flatten and axis are mutually exclusive')
    call encode_labels(a,ids,scores,input_rank);n=size(ids,1);p=size(ids,2)
    weights=broadcast_weights(w,n,p,input_rank,all_values)
    dim=0;if(present(axis))dim=axis
    if(all_values)then
      allocate(result%values(1,1),result%counts(1,1),terms(n*p))
    else
      call require(input_rank>0,'weighted_mode scalar input requires flatten')
      if(dim<0)dim=dim+input_rank
      call require(dim>=0.and.dim<input_rank,'weighted_mode axis out of range')
      if(dim==0)then
        allocate(result%values(1,p),result%counts(1,p),terms(n))
      else
        allocate(result%values(n,1),result%counts(n,1),terms(p))
      end if
    end if
    result%values=0;result%counts=0
    do c=1,size(scores)
      if(all_values)then
        k=0
        do i=1,n
          do j=1,p
            k=k+1;terms(k)=0
            if(ids(i,j)==c)terms(k)=weights(i,j)
          end do
        end do
        total=numpy_sum(terms)
        call update_mode(result%values(1,1),result%counts(1,1),scores(c),total)
      else if(dim==0)then
        do j=1,p
          terms=merge(weights(:,j),0._dp,ids(:,j)==c)
          if(p==1)then
            total=numpy_sum(terms)
          else
            total=0
            do i=1,n
              total=ieee_difference(total,-terms(i))
            end do
          end if
          call update_mode(result%values(1,j),result%counts(1,j),scores(c),total)
        end do
      else
        do i=1,n
          terms=merge(weights(i,:),0._dp,ids(i,:)==c);total=numpy_sum(terms)
          call update_mode(result%values(i,1),result%counts(i,1),scores(c),total)
        end do
      end if
    end do
  end function
end module
