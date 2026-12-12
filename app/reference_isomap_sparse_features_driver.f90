program reference_isomap_sparse_features_driver
 use sklearn_common,only:dp
 use sklearn_manifold,only:isomap
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(isomap)::model
 type(csr_matrix)::sx,sq
 real(dp)::x(23,17),q(6,17)
 real(dp),allocatable::z(:,:)
 character(20)::arg
 integer::i,j,k,m,layout,query,radius,lo,hi,t
 real(dp)::swap
 call get_command_argument(1,arg);read(arg,*)k
 m=1+mod(k-1,8);radius=mod((k-1)/8,2);layout=mod((k-1)/16,2);query=mod((k-1)/32,2)
 do j=1,17
  do i=1,23
   x(i,j)=0
   if(mod(i+3*j,5)==0.or.mod(2*i+j,7)==0)x(i,j)=sin(.17_dp*i*j)+.031_dp*i
  end do
 end do
 if(m==6.and.radius==1)x(1,:)=0
 q=x(3:8,:);q(:,2)=q(:,2)+.07_dp
 if(m==6.and.radius==1)q(1,:)=0
 model%n_neighbors=4;model%n_components=2;model%eigen_solver='dense'
 select case(m)
 case(1);model%metric='euclidean'
 case(2);model%metric='l2'
 case(3);model%metric='manhattan'
 case(4);model%metric='cityblock'
 case(5);model%metric='l1'
 case(6);model%metric='cosine'
 case(7);model%metric='minkowski';model%p=1
 case(8);model%metric='minkowski';model%p=2
 end select
 if(radius==1)then
  model%n_neighbors=0;model%radius=3.7_dp
  if(m>=3.and.m<=5.or.m==7)model%radius=8.3_dp
  if(m==6)model%radius=2.1_dp
 end if
 if(layout==1)model%path_method='D'
 sx=csr_from_dense(x);sq=csr_from_dense(q)
 if(layout==1)then
  do i=1,sx%n_rows
   lo=sx%indptr(i);hi=sx%indptr(i+1)-1
   do while(lo<hi)
    t=sx%indices(lo);sx%indices(lo)=sx%indices(hi);sx%indices(hi)=t
    swap=sx%data(lo);sx%data(lo)=sx%data(hi);sx%data(hi)=swap
    lo=lo+1;hi=hi-1
   end do
  end do
 end if
 z=model%fit_transform(sx)
 write(*,'(*(es25.16e3,1x))')model%dist_matrix_
 write(*,'(*(es25.16e3,1x))')z
 if(query==0)then
  z=model%transform(sq)
 else
  z=model%transform(q)
 end if
 write(*,'(*(es25.16e3,1x))')z
 write(*,'(*(es25.16e3,1x))')model%reconstruction_error()
end program
