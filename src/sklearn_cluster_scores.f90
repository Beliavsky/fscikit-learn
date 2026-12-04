! sklearn 1.6.1 metrics/cluster/_unsupervised.py CH and DB scores (BSD).
! Typed/ranked labels, immutable storage and quiet IEEE adapters are original MIT.
module sklearn_cluster_scores
 use sklearn_common,only:dp,require
 use sklearn_cluster_metrics_core,only:encode_labels,numpy_sum
 use sklearn_pairwise_distances,only:pairwise_distances
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::calinski_harabasz_score,davies_bouldin_score
contains
 subroutine validate(x,labels,codes,n_clusters)
  real(dp),intent(in)::x(:,:)
  class(*),intent(in)::labels(..)
  integer,allocatable,intent(out)::codes(:)
  integer,intent(out)::n_clusters
  call require(size(x,1)>0.and.size(x,2)>0,'clustering X must be nonempty')
  call require(all(ieee_is_finite(x)),'clustering X must be finite')
  codes=encode_labels(labels,size(x,1));n_clusters=maxval(codes)
  call require(n_clusters>1.and.n_clusters<size(x,1),'invalid number of clusters')
 end subroutine
 function mean_columns(x)result(mean)
  real(dp),intent(in)::x(:,:)
  real(dp)::mean(size(x,2))
  integer::i
  mean=0
  if(size(x,2)==1)then
   mean(1)=numpy_sum(x(:,1))
  else
   ! NumPy's C-order slow-axis reduction accumulates each feature in row order.
   do i=1,size(x,1)
    mean=mean+x(i,:)
   end do
  end if
  mean=mean/real(size(x,1),dp)
 end function
 real(dp)function squared_dispersion(x,mean)result(total)
  real(dp),intent(in)::x(:,:),mean(:)
  integer::p,n
  p=size(x,2);n=size(x)
  total=0._dp+reduce(1,n)
 contains
  real(dp)function item(index_)result(value)
   integer,intent(in)::index_
   real(dp)::delta
   delta=x((index_-1)/p+1,mod(index_-1,p)+1)-mean(mod(index_-1,p)+1)
   value=delta*delta
  end function
  recursive real(dp)function reduce(first,count_)result(value)
   integer,intent(in)::first,count_
   real(dp)::part(8)
   integer::i,j,whole,split
   value=-0._dp
   if(count_<8)then
    do i=first,first+count_-1
     value=value+item(i)
    end do
   else if(count_<=128)then
    do j=1,8
     part(j)=item(first+j-1)
    end do
    whole=count_-mod(count_,8)
    do i=first+8,first+whole-1,8
     do j=1,8
      part(j)=part(j)+item(i+j-1)
     end do
    end do
    value=((part(1)+part(2))+(part(3)+part(4)))+((part(5)+part(6))+(part(7)+part(8)))
    do i=first+whole,first+count_-1
     value=value+item(i)
    end do
   else
    split=count_/2;split=split-mod(split,8);value=reduce(first,split)+reduce(first+split,count_-split)
   end if
  end function
 end function
 real(dp)function calinski_harabasz_score(x,labels)result(value)
  real(dp),intent(in)::x(:,:)
  class(*),intent(in)::labels(..)
  integer,allocatable::codes(:),rows(:)
  real(dp),allocatable::cluster(:,:),mean(:),center(:)
  real(dp)::between,within
  integer::n,k,i,j
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call validate(x,labels,codes,k);n=size(x,1);mean=mean_columns(x);between=0;within=0
  do i=1,k
   rows=pack([(j,j=1,n)],codes==i);cluster=x(rows,:);center=mean_columns(cluster)
   between=between+real(size(rows),dp)*numpy_sum((center-mean)**2)
   within=within+squared_dispersion(cluster,center)
  end do
  value=1
  if(within/=0)value=between*real(n-k,dp)/(within*real(k-1,dp))
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 real(dp)function davies_bouldin_score(x,labels)result(value)
  real(dp),intent(in)::x(:,:)
  class(*),intent(in)::labels(..)
  integer,allocatable::codes(:),rows(:)
  real(dp),allocatable::cluster(:,:),center(:),centers(:,:),scatter(:),distances(:,:),scores(:),within(:,:)
  real(dp)::ratio,peak
  integer::n,k,p,i,j
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call validate(x,labels,codes,k);n=size(x,1);p=size(x,2)
  allocate(centers(k,p),scatter(k),scores(k))
  do i=1,k
   rows=pack([(j,j=1,n)],codes==i);cluster=x(rows,:);center=mean_columns(cluster);centers(i,:)=center
   within=pairwise_distances(cluster,reshape(center,[1,p]))
   scatter(i)=numpy_sum(within(:,1))/real(size(rows),dp)
  end do
  distances=pairwise_distances(centers)
  value=0
  if(.not.(all(abs(scatter)<=1.e-8_dp).or.all(abs(distances)<=1.e-8_dp)))then
   where(distances==0)distances=ieee_value(0._dp,ieee_positive_inf)
   do i=1,k
    peak=ieee_value(0._dp,ieee_negative_inf)
    do j=1,k
     ratio=(scatter(i)+scatter(j))/distances(i,j)
     if(ieee_is_nan(ratio))then
      peak=ratio;exit
     end if
     if(ratio>=peak)peak=ratio
    end do
    scores(i)=peak
   end do
   value=numpy_sum(scores)/real(k,dp)
  end if
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
end module
